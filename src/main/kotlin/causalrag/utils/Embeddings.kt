package causalrag.utils

import dev.langchain4j.model.openaiofficial.OpenAiOfficialEmbeddingModel
import kotlin.math.sqrt

internal val WORD_TOKENS = Regex("[\\p{L}\\p{N}_]+")

/**
 * Minimal embedding model contract used across retrieval and graph components.
 */
interface EmbeddingModel {
    /**
     * Encodes a single string into a numeric embedding vector.
     *
     * @param text Input text.
     * @return Embedding vector for [text].
     */
    fun encode(text: String): DoubleArray

    /**
     * Encodes multiple strings in order.
     *
     * @param texts Input texts.
     * @return Embedding vectors aligned with [texts].
     */
    fun encodeAll(texts: List<String>): List<DoubleArray> = texts.map { encode(it) }
}

/**
 * Adapter that exposes a LangChain4j embedding model through [EmbeddingModel].
 */
class LangChain4jEmbeddingModel(
    private val delegate: dev.langchain4j.model.embedding.EmbeddingModel,
) : EmbeddingModel {
    override fun encode(text: String): DoubleArray {
        val embedding = delegate.embed(text).content()
        val vector = embedding.vector()
        return DoubleArray(vector.size) { idx -> vector[idx].toDouble() }
    }
}

/**
 * Lightweight fallback embedding model based on token hashing.
 *
 * @param dimension Output vector size.
 */
class SimpleHashEmbedding(
    private val dimension: Int = 384,
) : EmbeddingModel {
    override fun encode(text: String): DoubleArray = hashTokens(WORD_TOKENS.findAll(text.lowercase()))

    internal fun upgradeLegacyVector(
        text: String,
        stored: DoubleArray,
    ): DoubleArray {
        if (stored.size != dimension || text.all { it.code < 128 }) return stored
        val old = hashTokens(ASCII_TOKENS.findAll(text.lowercase()))
        return if (old.contentEquals(stored)) encode(text) else stored
    }

    private fun hashTokens(matches: Sequence<MatchResult>): DoubleArray {
        val vector = DoubleArray(dimension)
        for (match in matches) {
            val idx = (match.value.hashCode() and Int.MAX_VALUE) % dimension
            vector[idx] += 1.0
        }
        return l2Normalize(vector)
    }

    companion object {
        internal const val PROVIDER = "hash-unicode"
        private val ASCII_TOKENS = Regex("[A-Za-z0-9_]+")
    }
}

/**
 * Computes cosine similarity between two embedding vectors.
 *
 * @param a First vector.
 * @param b Second vector.
 * @return Cosine similarity in the range `[-1, 1]`, or `0.0` when vectors are incompatible.
 */
fun cosineSimilarity(
    a: DoubleArray,
    b: DoubleArray,
): Double {
    if (a.isEmpty() || b.isEmpty() || a.size != b.size) return 0.0
    var dot = 0.0
    var normA = 0.0
    var normB = 0.0
    for (i in a.indices) {
        dot += a[i] * b[i]
        normA += a[i] * a[i]
        normB += b[i] * b[i]
    }
    if (normA == 0.0 || normB == 0.0) return 0.0
    return dot / (sqrt(normA) * sqrt(normB))
}

private fun l2Normalize(vector: DoubleArray): DoubleArray {
    var norm = 0.0
    for (v in vector) {
        norm += v * v
    }
    if (norm == 0.0) return vector
    val scale = 1.0 / sqrt(norm)
    for (i in vector.indices) {
        vector[i] *= scale
    }
    return vector
}

/**
 * Factory methods for constructing embedding backends used by the repository.
 */
object EmbeddingModelFactory {
    /**
     * Creates the default embedding model for the current environment.
     *
     * @param modelName Embedding model name.
     * @param apiKey Optional API key. When absent, falls back to [SimpleHashEmbedding].
     * @return Configured embedding model.
     */
    fun createDefault(
        modelName: String,
        apiKey: String? = System.getenv("OPENAI_API_KEY"),
    ): EmbeddingModel =
        if (!apiKey.isNullOrBlank()) {
            createOpenAi(modelName, apiKey)
        } else {
            SimpleHashEmbedding()
        }

    /**
     * Creates an OpenAI-backed embedding model.
     *
     * @param modelName Embedding model name.
     * @param apiKey OpenAI API key.
     * @return Configured embedding model.
     */
    fun createOpenAi(
        modelName: String,
        apiKey: String,
    ): EmbeddingModel {
        val openAi =
            OpenAiOfficialEmbeddingModel
                .builder()
                .apiKey(apiKey)
                .modelName(modelName)
                .build()
        return LangChain4jEmbeddingModel(openAi)
    }
}
