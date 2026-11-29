package nl.waterscreening;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.stream.Collectors;

import org.springframework.stereotype.Service;

@Service
public class PieceService {
    static final List<String> BAND_ORDER = List.of("0-5 %", "5-10 %", "10-20 %", "20-30 %", "30-100 %");

    private final PieceRepository repo;

    public PieceService(PieceRepository repo) {
        this.repo = repo;
    }

    public List<Piece> find(PieceQuery q) {
        return repo.all().stream().filter(q.predicate()).sorted(q.comparator()).toList();
    }

    public Map<String, Object> page(PieceQuery q, int offset, int limit) {
        List<Piece> hits = find(q);
        int from = Math.min(Math.max(offset, 0), hits.size());
        int to = Math.min(from + Math.max(limit, 0), hits.size());
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("total", hits.size());
        out.put("offset", from);
        out.put("limit", limit);
        out.put("items", hits.subList(from, to));
        return out;
    }

    /** Compact GeoJSON for the map: one point per piece with only the fields the map needs. */
    public Map<String, Object> geoJson(PieceQuery q) {
        List<Map<String, Object>> features = new ArrayList<>();
        for (Piece p : find(q)) {
            Map<String, Object> props = new LinkedHashMap<>();
            props.put("id", p.id());
            props.put("rank", q.withinKind() ? p.rankWithinKind() : p.rank());
            props.put("score", p.score());
            props.put("band", q.bandOf(p));
            props.put("kind", p.kind());
            props.put("board", p.board());
            props.put("status", p.status());
            props.put("sizeM", p.sizeM());
            Map<String, Object> geom = new LinkedHashMap<>();
            geom.put("type", "Point");
            geom.put("coordinates", List.of(p.lon(), p.lat()));
            Map<String, Object> f = new LinkedHashMap<>();
            f.put("type", "Feature");
            f.put("geometry", geom);
            f.put("properties", props);
            features.add(f);
        }
        Map<String, Object> fc = new LinkedHashMap<>();
        fc.put("type", "FeatureCollection");
        fc.put("features", features);
        return fc;
    }

    public Map<String, Object> summary() {
        List<Piece> all = repo.all();
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("pieces", all.size());
        out.put("showNdffStatus", repo.showNdff());
        out.put("bandOrder", BAND_ORDER);
        out.put("bandsPooled", count(all, Piece::band));
        out.put("bandsWithinKind", count(all, Piece::bandWithinKind));
        out.put("kinds", countSorted(all, Piece::kind));
        out.put("boards", countSorted(all, Piece::board));
        out.put("status", countSorted(all, Piece::status));
        out.put("cutoffs", repo.cutoffs());
        out.put("foundAtEffort", repo.found());
        out.put("effortLevels", List.of(5, 10, 20, 30));
        out.put("auc", repo.auc());
        out.put("bounds", bounds(all));
        return out;
    }

    private static Map<String, Long> count(List<Piece> all, java.util.function.Function<Piece, String> f) {
        Map<String, Long> raw = all.stream().collect(Collectors.groupingBy(f, Collectors.counting()));
        Map<String, Long> out = new LinkedHashMap<>();
        for (String b : BAND_ORDER) {
            out.put(b, raw.getOrDefault(b, 0L));
        }
        return out;
    }

    private static Map<String, Long> countSorted(List<Piece> all, java.util.function.Function<Piece, String> f) {
        return new TreeMap<>(all.stream().collect(Collectors.groupingBy(f, Collectors.counting())));
    }

    private static double[] bounds(List<Piece> all) {
        double minLon = Double.MAX_VALUE, minLat = Double.MAX_VALUE, maxLon = -Double.MAX_VALUE, maxLat = -Double.MAX_VALUE;
        for (Piece p : all) {
            minLon = Math.min(minLon, p.lon());
            maxLon = Math.max(maxLon, p.lon());
            minLat = Math.min(minLat, p.lat());
            maxLat = Math.max(maxLat, p.lat());
        }
        return new double[] {minLon, minLat, maxLon, maxLat};
    }

    public record BlockSummary(String blockId, int pieces, int top5, int top30, double meanScore, int bestRank,
                               double topEffortKm, double lon, double lat) {
    }

    /** One row per 5-km block: where the pieces with the highest scores are concentrated (for planning a field day). */
    public List<BlockSummary> blocks() {
        Map<String, List<Piece>> byBlock = repo.all().stream().collect(Collectors.groupingBy(Piece::blockId));
        List<BlockSummary> out = new ArrayList<>();
        byBlock.forEach((id, ps) -> out.add(new BlockSummary(
                id,
                ps.size(),
                (int) ps.stream().filter(p -> Piece.bandLimit(p.band()) <= 5).count(),
                (int) ps.stream().filter(p -> Piece.bandLimit(p.band()) <= 30).count(),
                round(ps.stream().mapToDouble(Piece::score).average().orElse(0), 3),
                ps.stream().mapToInt(Piece::rank).min().orElse(0),
                round(ps.stream().filter(p -> Piece.bandLimit(p.band()) <= 30)
                        .mapToDouble(p -> p.effortM() * Math.max(1.0, p.piecesRepresented())).sum() / 1000.0, 1),
                round(ps.stream().mapToDouble(Piece::lon).average().orElse(0), 5),
                round(ps.stream().mapToDouble(Piece::lat).average().orElse(0), 5))));
        out.sort(Comparator.comparingInt(BlockSummary::top5).reversed()
                .thenComparing(Comparator.comparingInt(BlockSummary::top30).reversed()));
        return out;
    }

    private static double round(double v, int d) {
        double f = Math.pow(10, d);
        return Math.round(v * f) / f;
    }

    public String toCsv(List<Piece> pieces) {
        StringBuilder sb = new StringBuilder();
        sb.append("rank,piece_id,score,network_band,cum_effort_pct,rank_within_kind,band_within_kind,kind,water_type,board,"
                + "width_class,size_m,length_m,area_m2,effort_m,block_id,ndff_status,lon,lat,x_rd,y_rd,pdok_id\n");
        for (Piece p : pieces) {
            sb.append(String.join(",",
                    Csv.escape(p.rank()), Csv.escape(p.id()), Csv.escape(p.score()), Csv.escape(p.band()),
                    Csv.escape(p.cumEffortPct()), Csv.escape(p.rankWithinKind()), Csv.escape(p.bandWithinKind()),
                    Csv.escape(p.kindLabel()), Csv.escape(p.waterType()), Csv.escape(p.board()),
                    Csv.escape(p.widthClass()), Csv.escape(p.sizeM()), Csv.escape(p.lengthM()), Csv.escape(p.areaM2()),
                    Csv.escape(p.effortM()), Csv.escape(p.blockId()), Csv.escape(p.statusLabel()),
                    Csv.escape(p.lon()), Csv.escape(p.lat()), Csv.escape(p.xRd()), Csv.escape(p.yRd()),
                    Csv.escape(p.pdokId()))).append('\n');
        }
        return sb.toString();
    }
}
