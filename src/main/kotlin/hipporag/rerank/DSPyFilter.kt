package hipporag.rerank

import hipporag.llm.BaseLLM
import hipporag.llm.TokenLimitedLLM
import hipporag.prompts.BEST_DSPY_PROMPT_JSON
import hipporag.utils.Message
import hipporag.utils.jsonWithDefaults
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import tools.jackson.core.json.JsonReadFeature
import tools.jackson.databind.DeserializationFeature
import tools.jackson.databind.json.JsonMapper
import java.io.File

/**
 * DSPy-inspired reranker that filters candidate facts using an LLM prompt.
 */
class DSPyFilter(
    private val llmModel: BaseLLM,
    private val rerankDspyFilePath: String? = null,
) {
    private val logger = KotlinLogging.logger {}
    private val json = jsonWithDefaults { ignoreUnknownKeys = true }

    private val factReader =
        JsonMapper
            .builder()
            .enable(JsonReadFeature.ALLOW_TRAILING_COMMA)
            .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
            .build()
    private val simpleEscapes =
        mapOf(
            '\\' to '\\',
            '\'' to '\'',
            '"' to '"',
            'a' to '\u0007',
            'b' to '\b',
            'f' to '\u000c',
            'n' to '\n',
            'r' to '\r',
            't' to '\t',
            'v' to '\u000b',
        )
    private val fieldHeader = Regex("""(?m)^[ \t]*\[\[ ## (\w+) ## \]\][ \t]*\r?$""")

    private val oneInputTemplate =
        """
        [[ ## question ## ]]
        {question}

        [[ ## fact_before_filter ## ]]
        {fact_before_filter}

        Respond with the corresponding output fields, starting with the field `[[ ## fact_after_filter ## ]]` (must be formatted as a valid Python Fact), and then ending with the marker for `[[ ## completed ## ]]`.
        """.trimIndent()

    private val oneOutputTemplate =
        """
        [[ ## fact_after_filter ## ]]
        {fact_after_filter}

        [[ ## completed ## ]]
        """.trimIndent()

    private val messageTemplate: List<Message> = buildTemplate()

    /**
     * Reranks [candidateFacts] for [query], returning filtered indices and facts.
     *
     * @param query The search query to match against.
     * @param candidateFacts List of candidate fact triples to filter.
     * @param candidateFactIndices Original indices of the candidate facts.
     * @param lenAfterRerank Maximum number of results to return after reranking.
     * @return Triple of (filtered indices, filtered facts, metadata map with model response or error).
     *         Returns no recognized facts if LLM inference fails, allowing dense passage retrieval.
     */
    fun rerank(
        query: String,
        candidateFacts: List<List<String>>,
        candidateFactIndices: List<Int>,
        lenAfterRerank: Int,
    ): Triple<List<Int>, List<List<String>>, Map<String, Any?>> {
        require(candidateFactIndices.size == candidateFacts.size) { "A fact index is required for every candidate" }
        if (candidateFacts.isEmpty() || lenAfterRerank <= 0) {
            return Triple(emptyList(), emptyList(), mapOf("facts_after_rerank" to emptyList<List<String>>()))
        }

        val factBeforeFilter =
            candidateFacts.joinToString(prefix = "{\"fact\": [", postfix = "]}") { fact ->
                fact.joinToString(prefix = "[", postfix = "]") { field ->
                    // json.dumps uses ASCII escapes and a space after each separator by default.
                    buildString {
                        for (char in JsonPrimitive(field).toString()) {
                            if (char.code in 32..126) append(char) else append("\\u" + char.code.toString(16).padStart(4, '0'))
                        }
                    }
                }
            }

        val userPrompt =
            fillTemplate(
                oneInputTemplate,
                mapOf(
                    "question" to query,
                    "fact_before_filter" to factBeforeFilter,
                ),
            )

        val messages = messageTemplate + Message(role = "user", content = userPrompt)

        return runCatching {
            val result = if (llmModel is TokenLimitedLLM) llmModel.inferWithMaxTokens(messages, 512) else llmModel.infer(messages)
            val filteredFacts = parseFacts(result.response)
            val (sortedIndices, sortedFacts) =
                matchFactsToCandidates(filteredFacts, candidateFacts, candidateFactIndices)
            Triple(
                sortedIndices.take(lenAfterRerank),
                sortedFacts.take(lenAfterRerank),
                mapOf("model_response" to result.response),
            )
        }.getOrElse { e ->
            logger.warn(e) { "DSPy rerank failed, using dense passage retrieval." }
            Triple(
                emptyList(),
                emptyList(),
                mapOf("error" to e.message.orEmpty()),
            )
        }
    }

    private fun parseFacts(response: String): List<List<String>> {
        val headers = fieldHeader.findAll(response).toList()
        val answers =
            if (headers.isEmpty()) {
                listOf(response)
            } else {
                headers.mapIndexedNotNull { index, header ->
                    if (header.groupValues[1] != "fact_after_filter") return@mapIndexedNotNull null
                    response.substring(header.range.last + 1, headers.getOrNull(index + 1)?.range?.first ?: response.length)
                }
            }
        for (answer in answers.asReversed()) {
            val text =
                answer
                    .trim()
                    .removePrefix("```json")
                    .removePrefix("```python")
                    .removePrefix("```")
                    .removeSuffix("```")
                    .trim()
            val parsed = runCatching { factReader.readTree(text) }.recoverCatching { factReader.readTree(pythonFactJson(text)) }.getOrNull()
            val rows = parsed?.get("fact") ?: continue
            if (!rows.isArray) continue
            return rows.mapNotNull { row ->
                if (!row.isArray || row.size() != 3 || row.any { !it.isString || it.asString().isBlank() }) return@mapNotNull null
                row.toList().map { it.asString().trim() }
            }
        }
        return emptyList()
    }

    // Translate Python literal syntax into JSON tokens without evaluating model output.
    private fun pythonFactJson(text: String): String =
        buildString {
            var i = 0
            while (i < text.length) {
                when (val token = text[i++]) {
                    '(' -> {
                        append('[')
                    }

                    ')' -> {
                        append(']')
                    }

                    '\'', '"' -> {
                        val value = StringBuilder()
                        while (i < text.length && text[i] != token) {
                            val c = text[i++]
                            if (c != '\\') {
                                value.append(c)
                                continue
                            }
                            val escape = text[i++]
                            val simple = simpleEscapes[escape]
                            if (simple != null) {
                                value.append(simple)
                                continue
                            }
                            when (escape) {
                                '\n' -> {
                                    continue
                                }

                                'x', 'u', 'U' -> {
                                    val digits =
                                        when (escape) {
                                            'x' -> 2
                                            'u' -> 4
                                            else -> 8
                                        }
                                    val hex = text.substring(i, i + digits)
                                    require(hex.all { it.digitToIntOrNull(16) != null })
                                    value.appendCodePoint(hex.toInt(16))
                                    i += digits
                                }

                                in '0'..'7' -> {
                                    val start = i - 1
                                    while (i < text.length && i - start < 3 && text[i] in '0'..'7') i++
                                    value.append(text.substring(start, i).toInt(8).toChar())
                                }

                                'N' -> {
                                    require(text[i++] == '{')
                                    val end = text.indexOf('}', i)
                                    value.appendCodePoint(Character.codePointOf(text.substring(i, end)))
                                    i = end + 1
                                }

                                else -> {
                                    value.append('\\').append(escape)
                                }
                            }
                        }
                        require(i < text.length)
                        i++
                        append(JsonPrimitive(value.toString()))
                    }

                    else -> {
                        append(token)
                    }
                }
            }
        }

    private fun fillTemplate(
        template: String,
        values: Map<String, String>,
    ): String {
        val pattern = Regex("\\{(question|fact_before_filter)\\}")
        return pattern.replace(template) { match ->
            values[match.groupValues[1]] ?: match.value
        }
    }

    private fun matchFactsToCandidates(
        filteredFacts: List<List<String>>,
        candidateFacts: List<List<String>>,
        candidateFactIndices: List<Int>,
    ): Pair<List<Int>, List<List<String>>> {
        val indices = mutableListOf<Int>()
        val facts = mutableListOf<List<String>>()
        val matched = mutableSetOf<Int>()

        for (fact in filteredFacts) {
            val exactIdx =
                candidateFacts.indices.firstOrNull { candidateFacts[it] == fact }
                    ?: -1
            val idx =
                if (exactIdx >= 0) {
                    exactIdx
                } else {
                    bestFuzzyMatchIndex(fact, candidateFacts)
                }
            if (idx >= 0 && idx !in matched) {
                matched.add(idx)
                indices.add(candidateFactIndices[idx])
                facts.add(candidateFacts[idx])
            }
        }

        return indices to facts
    }

    private fun bestFuzzyMatchIndex(
        fact: List<String>,
        candidates: List<List<String>>,
    ): Int {
        val matcher = FactSequenceMatcher(pythonFactText(fact, tuple = false))
        var best = -1
        var bestScore = -1.0
        var bestText = ""
        for ((index, candidate) in candidates.withIndex()) {
            val text = pythonFactText(candidate, tuple = true)
            val score = matcher.ratio(text)
            if (score > bestScore || (score == bestScore && text > bestText)) {
                best = index
                bestScore = score
                bestText = text
            }
        }
        return best
    }

    private fun buildTemplate(): List<Message> {
        val jsonText = loadPromptJson()
        val root = runCatching { json.parseToJsonElement(jsonText).jsonObject }.getOrNull()
        if (root == null) {
            logger.warn { "Failed to parse DSPy prompt JSON; using minimal fallback template." }
        }
        val prog = root?.get("prog")?.jsonObject
        val system = prog?.get("system")?.jsonPrimitive?.contentOrNull
        val demos = prog?.get("demos")?.jsonArray ?: JsonArray(emptyList())

        val messages = mutableListOf<Message>()
        if (system != null) {
            messages.add(Message(role = "system", content = system))
        } else {
            messages.add(
                Message(
                    role = "system",
                    content = "Filter facts relevant to the question. Output JSON only.",
                ),
            )
        }

        for (demo in demos) {
            val obj = demo.jsonObject
            val question = obj["question"]?.jsonPrimitive?.contentOrNull
            val factBefore = obj["fact_before_filter"]?.jsonPrimitive?.contentOrNull
            val factAfter = obj["fact_after_filter"]?.jsonPrimitive?.contentOrNull
            if (question == null || factBefore == null || factAfter == null) continue

            val userMsg =
                fillTemplate(oneInputTemplate, mapOf("question" to question, "fact_before_filter" to factBefore))
            val assistantMsg =
                oneOutputTemplate
                    .replace("{fact_after_filter}", factAfter)

            messages.add(Message(role = "user", content = userMsg))
            messages.add(Message(role = "assistant", content = assistantMsg))
        }

        return messages
    }

    private fun loadPromptJson(): String {
        val path = rerankDspyFilePath
        if (path != null) {
            val file = File(path)
            if (file.exists()) {
                return file.readText()
            }
        }
        return BEST_DSPY_PROMPT_JSON
    }
}
