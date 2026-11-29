package nl.waterscreening;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Repository;

import jakarta.annotation.PostConstruct;

/** Holds the ranked list in memory (a few thousand rows). The list is made by the ranking step; this application only reads it. */
@Repository
public class PieceRepository {
    private static final Logger log = LoggerFactory.getLogger(PieceRepository.class);

    private final Path dir;
    private final boolean showNdff;
    private List<Piece> pieces = List.of();
    private final Map<String, Piece> byId = new HashMap<>();
    private List<Double> found = List.of();
    private Double auc;
    private List<BandCutoff> cutoffs = List.of();

    public PieceRepository(@Value("${ranking.dir}") String dir, @Value("${ranking.show-ndff-status}") boolean showNdff) {
        this.dir = Path.of(dir);
        this.showNdff = showNdff;
    }

    public record BandCutoff(String band, String cumulative, double minScore, int piecesInList, long networkPiecesRepresented, double networkEffortSharePct) {
    }

    @PostConstruct
    void load() throws IOException {
        Path csv = dir.resolve("ranked_list.csv");
        if (!Files.exists(csv)) {
            throw new IllegalStateException("ranked_list.csv not found in " + dir.toAbsolutePath()
                    + ". Run the ranking step first or set RANKING_DIR.");
        }
        List<String> lines = Files.readAllLines(csv, StandardCharsets.UTF_8);
        Map<String, Integer> col = new HashMap<>();
        List<String> header = Csv.parseLine(lines.get(0));
        for (int i = 0; i < header.size(); i++) {
            col.put(header.get(i), i);
        }
        List<Piece> list = new ArrayList<>(lines.size());
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).isBlank()) {
                continue;
            }
            list.add(parse(Csv.parseLine(lines.get(i)), col));
        }
        list.sort((a, b) -> Integer.compare(a.rank(), b.rank()));
        pieces = List.copyOf(list);
        byId.clear();
        pieces.forEach(p -> byId.put(p.id(), p));
        loadReport();
        loadCutoffs();
        log.info("Loaded {} ranked pieces from {} (NDFF status shown: {})", pieces.size(), csv.toAbsolutePath(), showNdff);
    }

    private Piece parse(List<String> r, Map<String, Integer> c) {
        String kindLabel = r.get(c.get("kind_label"));
        String ndff = r.get(c.get("ndff_status"));
        String status = !showNdff ? "hidden"
                : ndff.startsWith("NDFF record") ? "recorded"
                : ndff.startsWith("NDFF surveyed") ? "surveyed" : "sample";
        return new Piece(
                Integer.parseInt(r.get(c.get("rank"))),
                r.get(c.get("piece_id")),
                Double.parseDouble(r.get(c.get("score"))),
                r.get(c.get("network_band")),
                Double.parseDouble(r.get(c.get("cum_effort_pct"))),
                Integer.parseInt(r.get(c.get("rank_within_kind"))),
                r.get(c.get("band_within_kind")),
                kindLabel.startsWith("line") ? "line" : "area",
                kindLabel,
                r.get(c.get("water_type")),
                r.get(c.get("board")),
                r.get(c.get("width_class")),
                Double.parseDouble(r.get(c.get("size_m"))),
                opt(r.get(c.get("length_m"))),
                opt(r.get(c.get("area_m2"))),
                Double.parseDouble(r.get(c.get("effort_m"))),
                r.get(c.get("main_drainage")),
                r.get(c.get("block_id")),
                Double.parseDouble(r.get(c.get("pieces_represented"))),
                status,
                showNdff ? ndff : "hidden",
                Double.parseDouble(r.get(c.get("lon"))),
                Double.parseDouble(r.get(c.get("lat"))),
                Double.parseDouble(r.get(c.get("x_rd"))),
                Double.parseDouble(r.get(c.get("y_rd"))),
                r.get(c.get("pdok_id")));
    }

    private static Double opt(String s) {
        return s == null || s.isBlank() ? null : Double.valueOf(s);
    }

    private void loadReport() throws IOException {
        Path p = dir.resolve("ranking_report.txt");
        found = List.of();
        auc = null;
        if (!Files.exists(p)) {
            return;
        }
        String text = Files.readString(p, StandardCharsets.UTF_8);
        Matcher m = Pattern.compile("found at 5, 10, 20, 30 % effort: ([0-9., ]+)").matcher(text);
        if (m.find()) {
            List<Double> f = new ArrayList<>();
            for (String s : m.group(1).split(",")) {
                f.add(Double.valueOf(s.trim()));
            }
            found = f;
        }
        Matcher a = Pattern.compile("AUC positives against surveyed negatives: ([0-9.]+)").matcher(text);
        if (a.find()) {
            auc = Double.valueOf(a.group(1));
        }
    }

    private void loadCutoffs() throws IOException {
        Path p = dir.resolve("band_cutoffs.csv");
        cutoffs = List.of();
        if (!Files.exists(p)) {
            return;
        }
        List<String> lines = Files.readAllLines(p, StandardCharsets.UTF_8);
        List<BandCutoff> out = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            List<String> r = Csv.parseLine(lines.get(i));
            if (r.size() >= 6) {
                out.add(new BandCutoff(r.get(0), r.get(1), Double.parseDouble(r.get(2)), Integer.parseInt(r.get(3)),
                        Math.round(Double.parseDouble(r.get(4))), Double.parseDouble(r.get(5))));
            }
        }
        cutoffs = out;
    }

    public List<Piece> all() {
        return pieces;
    }

    public Optional<Piece> byId(String id) {
        return Optional.ofNullable(byId.get(id));
    }

    public List<Double> found() {
        return found;
    }

    public Double auc() {
        return auc;
    }

    public List<BandCutoff> cutoffs() {
        return cutoffs;
    }

    public boolean showNdff() {
        return showNdff;
    }
}
