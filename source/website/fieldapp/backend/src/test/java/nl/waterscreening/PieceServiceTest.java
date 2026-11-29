package nl.waterscreening;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.Set;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class PieceServiceTest {
    private static PieceService service;

    @BeforeAll
    static void load() throws Exception {
        Path dir = Path.of(PieceServiceTest.class.getResource("/ranked_list.csv").toURI()).getParent();
        PieceRepository repo = new PieceRepository(dir.toString(), true);
        repo.load();
        service = new PieceService(repo);
    }

    private static PieceQuery q(String ranking, Set<Integer> bands, String kind, Set<String> statuses) {
        return new PieceQuery(ranking, bands, kind, null, statuses, null, null, null, "rank");
    }

    @Test
    void parsesQuotedFieldsAndStatus() {
        var all = service.find(q("pooled", null, null, null));
        assertEquals(4, all.size());
        assertEquals("A1", all.get(0).id());
        assertEquals("area", all.get(0).kind());
        assertEquals("recorded", all.get(0).status());
        assertEquals("surveyed", all.get(2).status());
        assertEquals("sample", all.get(3).status());
    }

    @Test
    void bandFilterFollowsRankingMode() {
        assertEquals(2, service.find(q("pooled", Set.of(5), null, null)).size());
        // within kind, L3 moves up to the 5-10 % band of the ditches
        assertEquals(1, service.find(q("kind", Set.of(10), null, null)).size());
        assertEquals("L3", service.find(q("kind", Set.of(10), null, null)).get(0).id());
    }

    @Test
    void kindAndStatusFilters() {
        assertEquals(3, service.find(q("pooled", null, "line", null)).size());
        assertEquals(3, service.find(q("pooled", null, null, Set.of("surveyed", "sample"))).size());
    }

    @Test
    void csvEscapesCommas() {
        String csv = service.toCsv(service.find(q("pooled", Set.of(5), null, null)));
        assertTrue(csv.contains("\"area (pond, lake or wide water)\""));
    }

    @Test
    void bandLimits() {
        assertEquals(5, Piece.bandLimit("0-5 %"));
        assertEquals(100, Piece.bandLimit("30-100 %"));
    }
}
