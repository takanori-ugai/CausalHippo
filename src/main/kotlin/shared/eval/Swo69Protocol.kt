package shared.eval

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.ollama.OllamaChatModel
import dev.langchain4j.model.openai.OpenAiChatModel
import lightrag.operate.removeThinkTags
import ragas.llms.LangChain4jLlm
import ragas.metrics.defaults.FaithfulnessMetric
import ragas.model.SingleTurnSample
import java.time.Duration
import java.util.concurrent.ConcurrentHashMap

/** The SWO69 launcher runs one condition per JVM and one question at a time. */
object Swo69Protocol {
    private val answerModel = System.getenv("SWO69_ANSWER_MODEL")
    val enabled = !answerModel.isNullOrBlank()
    val extractionModel: String? = if (enabled) System.getenv("SWO69_EXTRACTION_MODEL") else null
    private val chunks = ConcurrentHashMap.newKeySet<String>()
    private val failed = ConcurrentHashMap.newKeySet<String>()

    private val directions = ConcurrentHashMap.newKeySet<Pair<String, String>>()

    fun relation(source: String, target: String) {
        if (enabled) directions.add(source to target)
    }

    fun directions(): List<List<String>> = directions.sortedWith(compareBy({ it.first }, { it.second })).map { listOf(it.first, it.second) }

    fun beginSample() {
        directions.clear()
        chunks.clear()
        failed.clear()
    }

    fun extracting(id: String) {
        if (enabled) chunks.add(id)
    }

    fun malformed(id: String): Boolean {
        if (enabled) failed.add(id)
        return enabled
    }

    val processedChunks: Int? get() = if (enabled) chunks.size else null
    val malformedChunks: Int? get() = if (enabled) failed.size else null

    private val chat: ChatModel by lazy {
        val model = requireNotNull(answerModel)
        if (System.getenv("SWO69_BACKEND") == "openai") {
            OpenAiChatModel.builder()
                .baseUrl(requireNotNull(System.getenv("OPENAI_API_BASE")))
                .apiKey(requireNotNull(System.getenv("OPENAI_API_KEY")))
                .modelName(model)
                .reasoningEffort("none")
                .temperature(0.0)
                .timeout(Duration.ofMinutes(5))
                .build()
        } else {
            OllamaChatModel.builder()
                .baseUrl(requireNotNull(System.getenv("OLLAMA_BASE_URL")))
                .modelName(model)
                .temperature(0.0)
                .seed(42)
                .timeout(Duration.ofMinutes(5))
                .build()
        }
    }
    private val encoding by lazy { Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE) }
    private val judge by lazy { FaithfulnessMetric().apply { llm = LangChain4jLlm(chat) } }

    fun evidence(context: List<String>): List<String> {
        var remaining = 4000
        return buildList {
            for (passage in context.take(5)) {
                if (remaining <= 0) break
                val encoded = encoding.encode(passage, remaining).tokens
                if (encoded.size() > 0) {
                    add(encoding.decode(encoded))
                    remaining -= encoded.size() + 2
                }
            }
        }
    }

    suspend fun faithfulness(sample: SingleTurnSample): Double {
        if (sample.retrievedContexts.isNullOrEmpty() || sample.response.isNullOrBlank()) return 0.0
        val value = (judge.singleTurnAscore(sample) as Number).toDouble()
        check(value.isFinite()) { "Faithfulness judge returned no valid verdict" }
        return value
    }

    internal fun generate(question: String, retrieval: RetrievalAndAnswer): RetrievalAndAnswer {
        if (!enabled) return retrieval
        val start = System.nanoTime()
        val passages = evidence(retrieval.context)
        val prediction = answer(question, passages)
        val ms = (System.nanoTime() - start) / 1_000_000.0
        return retrieval.copy(context = passages, prediction = prediction, queryLatencyMs = retrieval.queryLatencyMs + ms, totalLatencyMs = retrieval.totalLatencyMs + ms)
    }

    private fun answer(question: String, evidence: List<String>): String =
        removeThinkTags(chat.chat("Use only the passages below. Answer in one or a few words.\n\n" +
            evidence.joinToString("\n\n") + "\n\nQuestion: " + question)).trim()
}

internal data class RetrievalAndAnswer(
    val context: List<String>,
    val prediction: String,
    val indexLatencyMs: Double,
    val queryLatencyMs: Double,
    val totalLatencyMs: Double,
)
