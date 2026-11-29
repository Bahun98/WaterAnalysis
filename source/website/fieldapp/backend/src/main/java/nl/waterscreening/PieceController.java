package nl.waterscreening;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

@RestController
@RequestMapping("/api")
public class PieceController {
    private final PieceService service;
    private final PieceRepository repo;

    public PieceController(PieceService service, PieceRepository repo) {
        this.service = service;
        this.repo = repo;
    }

    @GetMapping("/summary")
    public Map<String, Object> summary() {
        return service.summary();
    }

    @GetMapping("/pieces")
    public Map<String, Object> pieces(
            @RequestParam(defaultValue = "pooled") String ranking,
            @RequestParam(required = false) String bands,
            @RequestParam(required = false) String kind,
            @RequestParam(required = false) String board,
            @RequestParam(required = false) String status,
            @RequestParam(required = false) Double minScore,
            @RequestParam(required = false) String q,
            @RequestParam(required = false) String bbox,
            @RequestParam(defaultValue = "rank") String sort,
            @RequestParam(defaultValue = "0") int offset,
            @RequestParam(defaultValue = "50") int limit) {
        int capped = Math.min(Math.max(limit, 1), 500);
        return service.page(query(ranking, bands, kind, board, status, minScore, q, bbox, sort), offset, capped);
    }

    @GetMapping("/pieces.geojson")
    public Map<String, Object> geojson(
            @RequestParam(defaultValue = "pooled") String ranking,
            @RequestParam(required = false) String bands,
            @RequestParam(required = false) String kind,
            @RequestParam(required = false) String board,
            @RequestParam(required = false) String status,
            @RequestParam(required = false) Double minScore,
            @RequestParam(required = false) String q,
            @RequestParam(required = false) String bbox) {
        return service.geoJson(query(ranking, bands, kind, board, status, minScore, q, bbox, "rank"));
    }

    @GetMapping("/pieces/{id}")
    public Piece piece(@PathVariable String id) {
        return repo.byId(id).orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "No piece " + id));
    }

    @GetMapping("/blocks")
    public List<PieceService.BlockSummary> blocks() {
        return service.blocks();
    }

    @GetMapping(value = "/export.csv", produces = "text/csv")
    public ResponseEntity<byte[]> export(
            @RequestParam(defaultValue = "pooled") String ranking,
            @RequestParam(required = false) String bands,
            @RequestParam(required = false) String kind,
            @RequestParam(required = false) String board,
            @RequestParam(required = false) String status,
            @RequestParam(required = false) Double minScore,
            @RequestParam(required = false) String q,
            @RequestParam(required = false) String bbox,
            @RequestParam(defaultValue = "rank") String sort) {
        List<Piece> hits = service.find(query(ranking, bands, kind, board, status, minScore, q, bbox, sort));
        byte[] body = service.toCsv(hits).getBytes(StandardCharsets.UTF_8);
        return ResponseEntity.ok()
                .header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=\"pieces_to_check.csv\"")
                .contentType(MediaType.parseMediaType("text/csv; charset=utf-8"))
                .body(body);
    }

    private static PieceQuery query(String ranking, String bands, String kind, String board, String status,
                                    Double minScore, String q, String bbox, String sort) {
        Set<Integer> b = null;
        if (bands != null && !bands.isBlank()) {
            try {
                b = Arrays.stream(bands.split(",")).map(String::trim).map(Integer::valueOf).collect(Collectors.toSet());
            } catch (NumberFormatException e) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "bands must be a comma list of 5, 10, 20, 30, 100");
            }
        }
        double[] box = null;
        if (bbox != null && !bbox.isBlank()) {
            try {
                box = Arrays.stream(bbox.split(",")).mapToDouble(Double::parseDouble).toArray();
            } catch (NumberFormatException e) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "bbox must be minLon,minLat,maxLon,maxLat");
            }
            if (box.length != 4) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "bbox must be minLon,minLat,maxLon,maxLat");
            }
        }
        return new PieceQuery(ranking, b, kind, split(board), split(status), minScore, q, box, sort);
    }

    private static Set<String> split(String s) {
        if (s == null || s.isBlank()) {
            return null;
        }
        return Arrays.stream(s.split(",")).map(String::trim).filter(x -> !x.isEmpty()).collect(Collectors.toSet());
    }
}
