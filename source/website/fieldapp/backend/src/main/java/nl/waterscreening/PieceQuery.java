package nl.waterscreening;

import java.util.Comparator;
import java.util.Locale;
import java.util.Set;
import java.util.function.Predicate;

/**
 * Filter and sort settings of one request.
 *
 * @param ranking "pooled" (all pieces on one list, default) or "kind" (ditches and areas ranked separately, the
 *                within-kind rule of the ranking step)
 * @param bands   effort limits to include: 5, 10, 20, 30 or 100 (100 = the rest, 30-100 %); empty = all
 */
public record PieceQuery(
        String ranking,
        Set<Integer> bands,
        String kind,
        Set<String> boards,
        Set<String> statuses,
        Double minScore,
        String text,
        double[] bbox,
        String sort) {

    public boolean withinKind() {
        return "kind".equalsIgnoreCase(ranking);
    }

    public String bandOf(Piece p) {
        return withinKind() ? p.bandWithinKind() : p.band();
    }

    public Predicate<Piece> predicate() {
        Predicate<Piece> pr = p -> true;
        if (bands != null && !bands.isEmpty()) {
            pr = pr.and(p -> bands.contains(Piece.bandLimit(bandOf(p))));
        }
        if (kind != null && !kind.isBlank()) {
            pr = pr.and(p -> p.kind().equalsIgnoreCase(kind));
        }
        if (boards != null && !boards.isEmpty()) {
            pr = pr.and(p -> boards.contains(p.board()));
        }
        if (statuses != null && !statuses.isEmpty()) {
            pr = pr.and(p -> "hidden".equals(p.status()) || statuses.contains(p.status()));
        }
        if (minScore != null) {
            pr = pr.and(p -> p.score() >= minScore);
        }
        if (text != null && !text.isBlank()) {
            String t = text.toLowerCase(Locale.ROOT).trim();
            pr = pr.and(p -> p.id().toLowerCase(Locale.ROOT).contains(t)
                    || p.pdokId().toLowerCase(Locale.ROOT).contains(t)
                    || p.blockId().toLowerCase(Locale.ROOT).contains(t));
        }
        if (bbox != null && bbox.length == 4) {
            pr = pr.and(p -> p.lon() >= bbox[0] && p.lat() >= bbox[1] && p.lon() <= bbox[2] && p.lat() <= bbox[3]);
        }
        return pr;
    }

    public Comparator<Piece> comparator() {
        String s = sort == null ? "rank" : sort.toLowerCase(Locale.ROOT);
        return switch (s) {
            case "score" -> Comparator.comparingDouble(Piece::score).reversed();
            case "size" -> Comparator.comparingDouble(Piece::sizeM).reversed();
            default -> withinKind()
                    ? Comparator.comparingInt(Piece::rankWithinKind)
                    : Comparator.comparingInt(Piece::rank);
        };
    }
}
