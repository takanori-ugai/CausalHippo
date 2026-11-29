package lightrag.operate

import kotlinx.serialization.json.Json

/** Substitute only slots in the template, leaving braces inside evidence and user text intact. */
internal fun renderSlots(
    template: String,
    vararg values: Pair<String, String>,
): String {
    val replacements = values.toMap()
    return slot.replace(template) { replacements[it.groupValues[1]] ?: it.value }
}

private val slot = Regex("""\{(\w+)}""")

internal fun chunkLines(rows: List<Map<String, Any?>>): String =
    rows.joinToString("\n") { row ->
        Json.encodeToString(
            buildMap {
                put("reference_id", row["reference_id"]?.toString().orEmpty())
                put("content", row["content"]?.toString().orEmpty())
                row["content_headings"]?.toString()?.takeIf(String::isNotBlank)?.let { put("content_headings", it) }
            },
        )
    }

internal fun referenceLines(rows: List<Map<String, String>>): String =
    rows.joinToString("\n") { "[${it["reference_id"]}] ${it["file_path"]}" }

internal fun <T> fittingPrefix(
    rows: List<T>,
    fits: (List<T>) -> Boolean,
): List<T> {
    if (rows.isEmpty() || fits(rows)) return rows
    var low = 0
    var high = rows.lastIndex
    while (low < high) {
        val mid = low + (high - low + 1) / 2
        if (fits(rows.subList(0, mid))) low = mid else high = mid - 1
    }
    return rows.subList(0, low)
}
