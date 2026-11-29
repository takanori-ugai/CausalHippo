package hipporag.rerank

/** Character matching used by Python difflib.get_close_matches, with the model output as sequence B. */
internal class FactSequenceMatcher(
    text: String,
) {
    private val generated = text.codePoints().toArray()
    private val positions =
        generated.indices.groupBy { generated[it] }.filterValues { indices ->
            generated.size < 200 || indices.size <= generated.size / 100 + 1
        }

    private data class Region(
        val aStart: Int,
        val aEnd: Int,
        val bStart: Int,
        val bEnd: Int,
    )

    fun ratio(text: String): Double {
        val candidate = text.codePoints().toArray()
        val pending = ArrayDeque<Region>()
        pending.add(Region(0, candidate.size, 0, generated.size))
        var matched = 0
        while (pending.isNotEmpty()) {
            val region = pending.removeLast()
            var bestA = region.aStart
            var bestB = region.bStart
            var length = 0
            var previous = emptyMap<Int, Int>()
            for (a in region.aStart until region.aEnd) {
                val current = mutableMapOf<Int, Int>()
                for (b in positions[candidate[a]].orEmpty()) {
                    if (b < region.bStart) continue
                    if (b >= region.bEnd) break
                    val size = (previous[b - 1] ?: 0) + 1
                    current[b] = size
                    if (size > length) {
                        bestA = a - size + 1
                        bestB = b - size + 1
                        length = size
                    }
                }
                previous = current
            }
            // Extend through frequent characters omitted from the position index.
            while (bestA > region.aStart && bestB > region.bStart && candidate[bestA - 1] == generated[bestB - 1]) {
                bestA--
                bestB--
                length++
            }
            while (bestA + length < region.aEnd && bestB + length < region.bEnd && candidate[bestA + length] == generated[bestB + length]) {
                length++
            }
            if (length == 0) continue
            matched += length
            if (region.aStart < bestA && region.bStart < bestB) pending.add(Region(region.aStart, bestA, region.bStart, bestB))
            if (bestA + length < region.aEnd && bestB + length < region.bEnd) {
                pending.add(Region(bestA + length, region.aEnd, bestB + length, region.bEnd))
            }
        }
        return if (candidate.isEmpty() && generated.isEmpty()) 1.0 else 2.0 * matched / (candidate.size + generated.size)
    }
}

internal fun pythonFactText(
    fields: List<String>,
    tuple: Boolean,
): String =
    fields.joinToString(prefix = if (tuple) "(" else "[", postfix = if (tuple) ")" else "]") { field ->
        val quote = if ('\'' in field && '"' !in field) '"' else '\''
        val escaped =
            field
                .replace("\\", "\\\\")
                .replace(quote.toString(), "\\$quote")
                .replace("\n", "\\n")
                .replace("\t", "\\t")
                .replace("\r", "\\r")
        "$quote$escaped$quote"
    }
