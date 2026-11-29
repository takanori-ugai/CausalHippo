package com.youtu.graphrag.shared.decomposer

import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.llm.LlmClientFactory
import com.youtu.graphrag.shared.llm.LlmOutputParser
import io.github.oshai.kotlinlogging.KotlinLogging
import java.nio.file.Files
import java.nio.file.Path

class GraphQ(
    private val datasetName: String,
    private val config: ConfigManager,
    private val llmClient: LlmClient = LlmClientFactory.fromEnvironment(),
) {
    private val logger = KotlinLogging.logger {}

    fun decompose(
        question: String,
        schemaPath: String,
    ): Map<String, Any> {
        val normalizedQuestion = question.trim()
        require(normalizedQuestion.isNotEmpty()) { "Question must not be blank" }
        val parsed =
            try {
                val prompt = promptFormat(readSchema(schemaPath), normalizedQuestion)
                parseDecomposition(llmClient.complete(prompt))
            } catch (cancelled: kotlinx.coroutines.CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                logger.warn(error) { "Question decomposition failed; retrieving the original question." }
                null
            }
        val subQuestions = parsed?.first ?: listOf(mapOf("sub-question" to normalizedQuestion))
        val involvedTypes = parsed?.second ?: emptyInvolvedTypes()

        return mapOf(
            "dataset" to datasetName,
            "schema_path" to schemaPath,
            "sub_questions" to subQuestions,
            "involved_types" to involvedTypes,
            "mode" to config.triggers.mode,
        )
    }

    private fun readSchema(schemaPath: String): String {
        return runCatching {
            val path = Path.of(schemaPath)
            if (!Files.exists(path)) {
                return@runCatching ""
            }
            Files.readString(path)
        }.getOrElse { error ->
            logger.warn(error) { "Failed to read schema at '$schemaPath'" }
            ""
        }
    }

    private fun promptFormat(
        schema: String,
        question: String,
    ): String {
        val promptCandidates = decompositionPromptCandidates()
        val variables = mapOf("ontology" to schema, "question" to question)
        val type = promptCandidates.firstOrNull { config.prompts["decomposition"]?.containsKey(it) == true }
        if (type != null) return config.getPromptFormatted("decomposition", type, variables)

        val fallbackPromptType =
            if (promptCandidates.any { candidate -> candidate == "anony_chs" || candidate == "novel" }) {
                "novel"
            } else {
                "general"
            }
        return config.renderPrompt(inlineFallbackPrompt(fallbackPromptType), variables, "decomposition fallback")
    }

    private fun inlineFallbackPrompt(promptType: String): String =
        if (promptType == "novel") {
            """
            你是一个专业的问题分解大师，请根据以下问题和图本体模式，将问题分解为2-3个子问题，并识别涉及的schema类型。
            问题：{question}
            图本体模式：{ontology}
            返回JSON对象，格式如下：
            {
              "sub_questions": [{"sub-question": "..."}],
              "involved_types": {"nodes": [], "relations": [], "attributes": []}
            }
            """.trimIndent()
        } else {
            """
            You are a professional question decomposition expert specializing in multi-hop reasoning.
            Given the following ontology and question, decompose the question and return a concise JSON object:
            {
              "sub_questions": [{"sub-question": "..."}],
              "involved_types": {"nodes": [], "relations": [], "attributes": []}
            }
            Ontology:
            {ontology}
            Question: {question}
            """.trimIndent()
        }

    private fun decompositionPromptCandidates(): List<String> =
        when (datasetName.lowercase()) {
            "anony_chs" -> listOf("anony_chs", "novel", "general")

            "novel",
            "novel_chs",
            -> listOf("novel", "anony_chs", "general")

            else -> listOf("general")
        }

    private fun parseDecomposition(response: String): Pair<List<Map<String, String>>, Map<String, List<String>>>? {
        val parsed = LlmOutputParser.parseJsonValue(response) ?: return null
        return when (parsed) {
            is List<*> -> {
                val subQuestions = normalizeSubQuestions(parsed)
                if (subQuestions.isEmpty()) {
                    null
                } else {
                    subQuestions to emptyInvolvedTypes()
                }
            }

            is Map<*, *> -> {
                val normalizedMap =
                    parsed.entries.associate { (key, value) ->
                        key.toString() to value
                    }
                val subQuestions = normalizeSubQuestions(normalizedMap["sub_questions"])
                if (subQuestions.isEmpty()) {
                    null
                } else {
                    val involvedTypes = normalizeInvolvedTypes(normalizedMap["involved_types"])
                    subQuestions to involvedTypes
                }
            }

            else -> {
                null
            }
        }
    }

    private fun normalizeSubQuestions(value: Any?): List<Map<String, String>> {
        if (value !is List<*>) {
            return emptyList()
        }

        return value
            .mapNotNull { item ->
                val text =
                    when (item) {
                        is Map<*, *> -> {
                            (item["sub-question"] as? String) ?: (item["sub_question"] as? String)
                        }

                        is String -> {
                            item
                        }

                        else -> {
                            null
                        }
                    }?.trim()

                if (text.isNullOrBlank()) {
                    null
                } else {
                    mapOf("sub-question" to text)
                }
            }.distinct()
    }

    private fun normalizeInvolvedTypes(value: Any?): Map<String, List<String>> {
        if (value !is Map<*, *>) {
            return emptyInvolvedTypes()
        }

        return mapOf(
            "nodes" to toStringList(value["nodes"]),
            "relations" to toStringList(value["relations"]),
            "attributes" to toStringList(value["attributes"]),
        )
    }

    private fun toStringList(value: Any?): List<String> =
        when (value) {
            is List<*> -> {
                value
                    .filterIsInstance<String>()
                    .map { it.trim() }
                    .filter { it.isNotBlank() }
                    .distinct()
            }

            is String -> {
                listOf(value).map { it.trim() }.filter { it.isNotBlank() }.distinct()
            }

            else -> {
                emptyList()
            }
        }

    private fun emptyInvolvedTypes(): Map<String, List<String>> =
        mapOf(
            "nodes" to emptyList(),
            "relations" to emptyList(),
            "attributes" to emptyList(),
        )
}
