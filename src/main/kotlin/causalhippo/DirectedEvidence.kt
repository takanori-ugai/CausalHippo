package causalhippo

// Match directed assertions within a clause, using positive causation only for unlabeled or positive edges.
internal fun supportsDirectedRelation(
    passage: String,
    cause: String,
    effect: String,
    predicates: Set<String> = emptySet(),
): Boolean {
    val source = phrasePattern(cause)
    val target = phrasePattern(effect)
    val active = """(?:causes?|caused|leads?\s+to|led\s+to|results?\s+in|resulted\s+in|triggers?|triggered)"""
    val passive = """(?:(?:is|are|was|were)\s+caused\s+by|results?\s+from|resulted\s+from|(?:is|are|was|were)\s+due\s+to)"""
    val positive = Regex(active, RegexOption.IGNORE_CASE)
    val alternatives =
        predicates
            .map {
                it.trim()
            }.filter { it.isNotEmpty() && !positive.matches(it) }
            .map { "$source\\s+${phrasePattern(it)}\\s+$target" }
            .toMutableList()
    if (predicates.isEmpty() ||
        predicates.any { positive.matches(it.trim()) }
    ) {
        alternatives.add("""(?:$source\s+$active\s+$target|$target\s+$passive\s+$source)""")
    }
    val assertion = Regex(alternatives.joinToString("|", "(?:", ")"), RegexOption.IGNORE_CASE)
    return alternatives.isNotEmpty() &&
        clause.findAll(passage).any { match ->
            val text = match.value
            !text.endsWith('?') && !uncertainty.containsMatchIn(text) && assertion.containsMatchIn(text)
        }
}

private val clause = Regex("""[^.!?;]+[.!?;]?""")
private val uncertainty = Regex("""\b(?:no|not|never|false|denies?|neither|cannot|may|might|could|whether)\b""", RegexOption.IGNORE_CASE)

private fun phrasePattern(phrase: String): String =
    phrase.trim().split(Regex("\\s+")).joinToString("\\s+", "(?<![\\p{L}\\p{N}_])", "(?![\\p{L}\\p{N}_])", transform = Regex::escape)

// Latin-script labels need word boundaries. Labels in unsegmented text can occur next to other characters.
private val wordCharacter = Regex("""[\p{IsLatin}\p{M}\p{N}_]""")

internal fun nodeMentionPattern(label: String): Regex {
    val phrase = label.trim()
    if (phrase.isEmpty()) return Regex("(?!)")
    val prefix = if (wordCharacter.matches(phrase.first().toString())) "(?<!$wordCharacter)" else ""
    val suffix = if (wordCharacter.matches(phrase.last().toString())) "(?!$wordCharacter)" else ""
    return Regex(phrase.split(Regex("\\s+")).joinToString("\\s+", prefix, suffix, transform = Regex::escape))
}
