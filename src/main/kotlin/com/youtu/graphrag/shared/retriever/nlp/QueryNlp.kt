package com.youtu.graphrag.shared.retriever.nlp

import java.util.Locale

data class QueryNlpAnalysis(
    val entities: List<String> = emptyList(),
    val keyTerms: List<String> = emptyList(),
    val keywords: List<String> = emptyList(),
) {
    fun enhancedQuestion(originalQuestion: String): String {
        val trimmed = originalQuestion.trim()
        if (trimmed.isBlank()) {
            return trimmed
        }

        val enhancedParts = mutableListOf(trimmed)
        if (entities.isNotEmpty()) {
            enhancedParts.add("Entities: ${entities.joinToString(", ")}")
        }
        if (keyTerms.isNotEmpty()) {
            enhancedParts.add("Key terms: ${keyTerms.joinToString(", ")}")
        }
        return enhancedParts.joinToString(" ")
    }

    fun normalizedKeywordSet(): Set<String> =
        keywords
            .asSequence()
            .map { keyword -> keyword.trim().lowercase(Locale.ROOT) }
            .filter { keyword -> keyword.isNotBlank() }
            .toSet()
}

interface QueryNlp {
    fun analyze(question: String): QueryNlpAnalysis
}

/** Anonymous benchmark entities, including identifiers directly adjacent to CJK text. */
internal object AnonymousEntities {
    val pattern = Regex("""(?<![a-zA-Z0-9_])[a-zA-Z][a-zA-Z0-9_]*#[0-9]+(?![a-zA-Z0-9_])""")
    private val word = Regex("""[\p{L}\p{N}_]{2,}""")

    fun tokens(text: String): Sequence<String> =
        sequence {
            val normalized = text.lowercase(Locale.ROOT)
            var start = 0
            for (id in pattern.findAll(normalized)) {
                yieldAll(word.findAll(normalized.substring(start, id.range.first)).map { it.value })
                yield(id.value)
                start = id.range.last + 1
            }
            yieldAll(word.findAll(normalized.substring(start)).map { it.value })
        }

    fun matchCount(
        text: String,
        keywords: Set<String>,
    ): Int {
        val normalized = text.lowercase(Locale.ROOT)
        val ids = if (keywords.any { '#' in it }) pattern.findAll(normalized).map { it.value }.toSet() else emptySet()
        return keywords.count { if ('#' in it && pattern.matches(it)) it in ids else it in normalized }
    }
}

internal fun QueryNlp.analyzeQuestion(question: String): QueryNlpAnalysis {
    val ids =
        AnonymousEntities.pattern
            .findAll(question)
            .map { it.value }
            .distinct()
            .toList()
    if (ids.isEmpty()) return analyze(question)
    val analysis = analyze(AnonymousEntities.pattern.replace(question, " "))
    return analysis.copy(
        entities = (ids + analysis.entities).distinct(),
        keywords = (ids.map { it.lowercase(Locale.ROOT) } + analysis.keywords).distinct(),
    )
}
