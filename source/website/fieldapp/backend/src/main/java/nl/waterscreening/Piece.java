package nl.waterscreening;

/** One ranked water piece (a row of ranked_list.csv). */
public record Piece(
        int rank,
        String id,
        double score,
        String band,
        double cumEffortPct,
        int rankWithinKind,
        String bandWithinKind,
        String kind,          // "line" (ditch or stream) or "area" (pond, lake or wide water)
        String kindLabel,
        String waterType,
        String board,
        String widthClass,
        double sizeM,
        Double lengthM,
        Double areaM2,
        double effortM,
        String mainDrainage,
        String blockId,
        double piecesRepresented,
        String status,        // recorded | surveyed | sample | hidden
        String statusLabel,
        double lon,
        double lat,
        double xRd,
        double yRd,
        String pdokId) {

    /** Position of the band in the cumulative order 0-5 %, 5-10 %, 10-20 %, 20-30 %, 30-100 %: 5, 10, 20, 30 or 100. */
    public static int bandLimit(String band) {
        return switch (band) {
            case "0-5 %" -> 5;
            case "5-10 %" -> 10;
            case "10-20 %" -> 20;
            case "20-30 %" -> 30;
            default -> 100;
        };
    }
}
