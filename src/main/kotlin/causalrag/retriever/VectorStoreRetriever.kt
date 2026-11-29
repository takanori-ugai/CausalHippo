package causalrag.retriever

import causalrag.utils.EmbeddingModel
import causalrag.utils.EmbeddingModelFactory
import causalrag.utils.SimpleHashEmbedding
import causalrag.utils.cosineSimilarity
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import shared.rag.publishSnapshotFiles
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.util.UUID

private val logger = KotlinLogging.logger {}
private const val DEFAULT_LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
private const val DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
private const val DEFAULT_HASH_DIMENSION = 384
private val OPENAI_EMBEDDING_DIMENSIONS =
    mapOf(
        "text-embedding-3-small" to 1536,
        "text-embedding-3-large" to 3072,
        "text-embedding-ada-002" to 1536,
    )

/**
 * In-memory vector retriever with optional JSON-based caching.
 *
 * @param embeddingModel Embedding model name used when creating an encoder internally.
 * @param backend Vector store backend label; the current implementation stores vectors in memory.
 * @param dimension Optional embedding dimension for fallback hash-based embeddings.
 * @param batchSize Number of texts encoded per batch during indexing.
 * @param cacheDir Optional directory used to persist cached vectors and metadata.
 * @param indexPath Optional path to a previously cached index loaded during initialization.
 * @param embeddingApiKey Optional API key used when creating an external embedding model.
 * @param embeddingModelOverride Optional pre-configured [EmbeddingModel] used instead of creating one.
 */
@Suppress("TooGenericExceptionCaught")
class VectorStoreRetriever(
    embeddingModel: String = DEFAULT_LOCAL_EMBEDDING_MODEL,
    private val backend: String = "memory",
    private val dimension: Int? = null,
    private val batchSize: Int = 32,
    private val cacheDir: String? = null,
    indexPath: String? = null,
    embeddingApiKey: String? = null,
    embeddingModelOverride: EmbeddingModel? = null,
) : SemanticRetriever {
    private val resolvedEmbeddingModel =
        resolveEmbeddingModelName(
            configuredModel = embeddingModel,
            embeddingApiKey = embeddingApiKey,
            embeddingModelOverride = embeddingModelOverride,
        )
    private val expectedVectorDimension = resolveExpectedVectorDimension(resolvedEmbeddingModel, embeddingApiKey)
    private val encoder: EmbeddingModel? =
        embeddingModelOverride ?: run {
            if (!embeddingApiKey.isNullOrBlank()) {
                EmbeddingModelFactory.createOpenAi(resolvedEmbeddingModel, embeddingApiKey)
            } else {
                SimpleHashEmbedding(expectedVectorDimension ?: DEFAULT_HASH_DIMENSION)
            }
        }
    private val embeddingProvider =
        when {
            embeddingModelOverride != null -> embeddingModelOverride.javaClass.name
            !embeddingApiKey.isNullOrBlank() -> "openai"
            else -> SimpleHashEmbedding.PROVIDER
        }
    internal val embeddingIdentity = "$embeddingProvider:$resolvedEmbeddingModel"

    internal fun isLegacyHashIdentity(identity: Any?): Boolean =
        embeddingProvider == SimpleHashEmbedding.PROVIDER && identity == "hash:$resolvedEmbeddingModel"

    private val vectors = mutableListOf<DoubleArray>()
    private val passages = mutableListOf<String>()
    private val metadata = mutableListOf<Map<String, Any>>()

    init {
        logger.info { "Vector store backend: $backend" }
        if (indexPath != null) {
            loadCached(indexPath)
        }
    }

    /**
     * Indexes a corpus of texts into the vector store.
     *
     * @param texts Text passages to index.
     * @param metadata Optional metadata aligned with [texts].
     * @param ids Optional identifiers aligned with [texts].
     * @param storeOriginal Whether to retain the original passages and metadata.
     */
    fun indexCorpus(
        texts: List<String>,
        metadata: List<Map<String, Any>>? = null,
        ids: List<String>? = null,
        storeOriginal: Boolean = true,
    ) {
        if (texts.isEmpty()) {
            logger.warn { "Empty corpus provided for indexing" }
            return
        }
        if (encoder == null) {
            logger.error { "Encoder not initialized, cannot index corpus" }
            return
        }
        val normalizedMetadata =
            when {
                metadata == null -> {
                    texts.mapIndexed { idx, _ -> mapOf("id" to idx.toString(), "position" to idx) }
                }

                metadata.size != texts.size -> {
                    logger.warn { "Metadata length (${metadata.size}) doesn't match texts (${texts.size})" }
                    texts.mapIndexed { idx, _ -> mapOf("id" to idx.toString(), "position" to idx) }
                }

                else -> {
                    metadata
                }
            }
        val explicitIds = ids?.takeIf { it.size == texts.size }
        val rows =
            normalizedMetadata.mapIndexed { index, row ->
                row + ("id" to (explicitIds?.get(index) ?: row["id"]?.toString() ?: index.toString()))
            }

        if (!storeOriginal) {
            logger.warn {
                "storeOriginal=false is not compatible with the current search API; " +
                    "retaining passages to keep hits aligned with vectors."
            }
        }
        restoreState(IndexState(texts, rows, embed(texts)))

        if (cacheDir != null) {
            cacheVectors(cacheDir)
        }

        logger.info { "Indexed ${texts.size} passages" }
    }

    internal data class IndexState(
        val passages: List<String>,
        val metadata: List<Map<String, Any>>,
        val vectors: List<DoubleArray>,
    )

    internal fun snapshotState(): IndexState = IndexState(passages.toList(), metadata.toList(), vectors.toList())

    internal fun restoreState(state: IndexState) {
        val dimension = expectedVectorDimension ?: state.vectors.firstOrNull()?.size
        require(state.vectors.size == state.passages.size && state.metadata.size == state.passages.size)
        require(state.vectors.all { it.isNotEmpty() && it.size == dimension && it.all(Double::isFinite) }) {
            "Invalid passage embeddings in restored index"
        }
        clearIndex()
        passages.addAll(state.passages)
        metadata.addAll(state.metadata)
        vectors.addAll(state.vectors)
    }

    internal fun appendCorpus(texts: List<String>) {
        val newVectors = embed(texts)
        val start = passages.size
        passages.addAll(texts)
        vectors.addAll(newVectors)
        metadata.addAll(
            texts.indices.map { offset ->
                mapOf("id" to UUID.randomUUID().toString(), "position" to start + offset)
            },
        )
    }

    private fun embed(texts: List<String>): List<DoubleArray> {
        val model = checkNotNull(encoder)
        val encoded =
            texts.chunked(batchSize).flatMap { batch ->
                model.encodeAll(batch).also { check(it.size == batch.size) { "Embedding batch size mismatch" } }
            }
        val dimension = expectedVectorDimension ?: encoded.firstOrNull()?.size
        check(encoded.all { it.isNotEmpty() && it.size == dimension && it.all(Double::isFinite) }) {
            "Invalid passage embeddings"
        }
        return encoded
    }

    /**
     * Searches the indexed corpus and returns matching passages only.
     *
     * @param query User query.
     * @param topK Maximum number of matches to return.
     * @param threshold Optional minimum cosine similarity.
     * @return Matching passages ordered by score.
     */
    fun search(
        query: String,
        topK: Int = 5,
        threshold: Double? = null,
    ): List<String> = searchIndexed(query, topK, threshold).map { it.passage }

    /**
     * Searches the indexed corpus and returns passage-score pairs.
     *
     * @param query User query.
     * @param topK Maximum number of matches to return.
     * @param threshold Optional minimum cosine similarity.
     * @return Matching passages with similarity scores.
     */
    override fun searchWithScores(
        query: String,
        topK: Int,
    ): List<Pair<String, Double>> = searchIndexed(query, topK, threshold = null).map { it.passage to it.score }

    /**
     * Searches the indexed corpus and returns passage-score pairs.
     *
     * @param query User query.
     * @param topK Maximum number of matches to return.
     * @param threshold Optional minimum cosine similarity.
     * @return Matching passages with similarity scores.
     */
    fun searchWithScores(
        query: String,
        topK: Int = 5,
        threshold: Double? = null,
    ): List<Pair<String, Double>> = searchIndexed(query, topK, threshold).map { it.passage to it.score }

    private data class SearchHit(
        val index: Int,
        val passage: String,
        val score: Double,
    )

    private fun searchIndexed(
        query: String,
        topK: Int,
        threshold: Double?,
    ): List<SearchHit> {
        if (encoder == null) {
            logger.error { "Encoder not initialized, cannot search" }
            return emptyList()
        }
        if (vectors.isEmpty()) return emptyList()
        val qEmb = encoder.encode(query)
        if (passages.size != vectors.size) {
            logger.error { "Indexed data is inconsistent: vectors=${vectors.size}, passages=${passages.size}" }
            return emptyList()
        }
        val vectorDimension = vectors.firstOrNull()?.size ?: return emptyList()
        if (qEmb.size != vectorDimension) {
            logger.error {
                "Query embedding dimension (${qEmb.size}) does not match indexed vectors ($vectorDimension)"
            }
            return emptyList()
        }
        val scores = mutableListOf<Pair<Int, Double>>()
        for (i in vectors.indices) {
            val sim = cosineSimilarity(qEmb, vectors[i])
            if (threshold == null || sim >= threshold) {
                scores.add(i to sim)
            }
        }
        val ranked = scores.sortedByDescending { it.second }.take(topK)
        return ranked.map { (idx, score) ->
            SearchHit(idx, passages[idx], score)
        }
    }

    /**
     * Searches the indexed corpus and returns passages with metadata.
     *
     * @param query User query.
     * @param topK Maximum number of matches to return.
     * @param threshold Optional minimum cosine similarity.
     * @return Result maps including passage text, metadata, score, and rank.
     */
    fun searchWithMetadata(
        query: String,
        topK: Int = 5,
        threshold: Double? = null,
    ): List<Map<String, Any>> {
        val results = searchIndexed(query, topK, threshold)
        val output = mutableListOf<Map<String, Any>>()
        for ((rank, entry) in results.withIndex()) {
            val meta = if (entry.index in metadata.indices) metadata[entry.index] else emptyMap()
            output.add(
                mapOf(
                    "passage" to entry.passage,
                    "score" to entry.score,
                    "metadata" to meta,
                    "rank" to (rank + 1),
                ),
            )
        }
        return output
    }

    private fun cacheVectors(dir: String): Boolean =
        try {
            val json = Json { prettyPrint = true }
            val vectorsJson =
                buildJsonArray {
                    vectors.forEach { vec ->
                        add(buildJsonArray { vec.forEach { add(JsonPrimitive(it)) } })
                    }
                }
            val metaJson =
                buildJsonObject {
                    putJsonArray("ids") {
                        metadata.forEachIndexed { index, row -> add(JsonPrimitive(row["id"]?.toString() ?: index.toString())) }
                    }
                    put("metadata", buildJsonArray { metadata.forEach { add(mapToJson(it)) } })
                    put("passages", buildJsonArray { passages.forEach { add(JsonPrimitive(it)) } })
                    put("backend", JsonPrimitive(backend))
                    put("embedding_model", JsonPrimitive(resolvedEmbeddingModel))
                    put("embedding_provider", JsonPrimitive(embeddingProvider))
                    put("vector_dimension", JsonPrimitive(vectors.firstOrNull()?.size ?: 0))
                }
            publishSnapshotFiles(Path.of(dir), listOf("vectors.json", "metadata.json")) { staging ->
                Files.writeString(staging.resolve("vectors.json"), json.encodeToString(JsonElement.serializer(), vectorsJson))
                Files.writeString(staging.resolve("metadata.json"), json.encodeToString(JsonElement.serializer(), metaJson))
            }
            logger.info { "Cached vectors to $dir" }
            true
        } catch (ex: IOException) {
            logger.error(ex) { "Error caching vectors" }
            false
        } catch (ex: RuntimeException) {
            logger.error(ex) { "Error caching vectors" }
            false
        }

    /**
     * Loads cached vectors and metadata from disk.
     *
     * @param cacheDir Directory containing `vectors.json` and `metadata.json`.
     * @return `true` when the cache is loaded successfully.
     */
    fun loadCached(cacheDir: String): Boolean {
        val vectorsPath = Path.of(cacheDir, "vectors.json")
        val metaPath = Path.of(cacheDir, "metadata.json")
        if (!Files.exists(vectorsPath) || !Files.exists(metaPath)) {
            logger.error { "Cache files not found in $cacheDir" }
            return false
        }
        return try {
            val json = Json { ignoreUnknownKeys = true }
            val vectorsJson = json.parseToJsonElement(Files.readString(vectorsPath)) as? JsonArray
            val metaJson = json.parseToJsonElement(Files.readString(metaPath)) as? JsonObject
            if (vectorsJson == null || metaJson == null) return false
            val cachedModel = (metaJson["embedding_model"] as? JsonPrimitive)?.content
            if (cachedModel != null && cachedModel != resolvedEmbeddingModel) {
                logger.error { "Cached embedding model $cachedModel does not match $resolvedEmbeddingModel" }
                return false
            }
            val cachedProvider = (metaJson["embedding_provider"] as? JsonPrimitive)?.content
            val legacyHash = encoder is SimpleHashEmbedding && (cachedProvider == null || cachedProvider == "hash")
            if (cachedProvider != null && cachedProvider != embeddingProvider && !legacyHash) return false

            val loadedVectors =
                vectorsJson.map { row ->
                    (row as JsonArray).map { (it as JsonPrimitive).content.toDouble() }.toDoubleArray()
                }
            val loadedPassages =
                (metaJson["passages"] as? JsonArray).orEmpty().map { (it as JsonPrimitive).content }
            val actualDimension = loadedVectors.firstOrNull()?.size ?: 0
            val cachedDimension = (metaJson["vector_dimension"] as? JsonPrimitive)?.content?.toIntOrNull()
            if (loadedVectors.size != loadedPassages.size ||
                loadedVectors.any { it.isEmpty() || it.size != actualDimension || !it.all(Double::isFinite) } ||
                (cachedDimension != null && cachedDimension != actualDimension) ||
                (loadedVectors.isNotEmpty() && expectedVectorDimension != null && actualDimension != expectedVectorDimension)
            ) {
                logger.error { "Cached vector index has inconsistent passages or dimensions" }
                return false
            }
            val metadataRows = metaJson["metadata"] as? JsonArray
            val ids = metaJson["ids"] as? JsonArray
            val loadedMetadata =
                loadedPassages.indices.map { position ->
                    val row = (metadataRows?.getOrNull(position) as? JsonObject)?.let(::jsonObjectToMap).orEmpty()
                    val id = (ids?.getOrNull(position) as? JsonPrimitive)?.content ?: position.toString()
                    val restoredId = if (id == position.toString()) row["id"]?.toString() ?: id else id
                    mapOf("position" to position) + row + ("id" to restoredId)
                }
            val compatibleVectors =
                if (legacyHash) {
                    loadedVectors.mapIndexed { i, vector -> encoder.upgradeLegacyVector(loadedPassages[i], vector) }
                } else {
                    loadedVectors
                }
            restoreState(IndexState(loadedPassages, loadedMetadata, compatibleVectors))
            logger.info { "Loaded ${vectors.size} vectors from cache" }
            true
        } catch (ex: IOException) {
            logger.error(ex) { "Error loading cached vectors" }
            false
        } catch (ex: RuntimeException) {
            logger.error(ex) { "Error loading cached vectors" }
            false
        }
    }

    /**
     * Saves the current vector index to disk.
     *
     * @param dir Destination directory.
     * @return `true` when the index is saved successfully.
     */
    fun saveIndex(dir: String): Boolean =
        try {
            cacheVectors(dir)
        } catch (ex: IOException) {
            logger.error(ex) { "Error saving index" }
            false
        } catch (ex: RuntimeException) {
            logger.error(ex) { "Error saving index" }
            false
        }

    /**
     * Loads a previously saved vector index from disk.
     *
     * @param dir Source directory.
     * @return `true` when the index is loaded successfully.
     */
    fun loadIndex(dir: String): Boolean = loadCached(dir)

    /**
     * Returns the passages currently stored in the vector index.
     *
     * @return Indexed passages in storage order.
     */
    fun getPassages(): List<String> = passages.toList()

    /**
     * Returns metadata currently stored in the vector index.
     *
     * @return Metadata entries aligned with [getPassages].
     */
    fun getMetadata(): List<Map<String, Any>> = metadata.toList()

    /**
     * Returns raw vectors currently stored in the index.
     *
     * @return Defensive copies of indexed vectors.
     */
    fun getVectors(): List<DoubleArray> = vectors.map { it.copyOf() }

    /**
     * Encodes arbitrary text with the retriever's configured encoder.
     *
     * @param text Input text to embed.
     * @return Embedding vector or `null` when the encoder is unavailable.
     */
    fun encodeForQuery(text: String): DoubleArray? = encoder?.encode(text)

    /**
     * Clears all in-memory vectors, passages, and metadata.
     */
    fun clear() {
        clearIndex()
    }

    private fun clearIndex() {
        vectors.clear()
        passages.clear()
        metadata.clear()
    }

    private fun mapToJson(map: Map<String, Any>): JsonObject =
        buildJsonObject {
            for ((k, v) in map) {
                when (v) {
                    is Int -> put(k, v)
                    is Long -> put(k, v)
                    is Number -> put(k, v.toDouble())
                    is Boolean -> put(k, v)
                    else -> put(k, v.toString())
                }
            }
        }

    private fun jsonObjectToMap(obj: JsonObject): Map<String, Any> {
        val result = mutableMapOf<String, Any>()
        for ((k, v) in obj) {
            when (v) {
                is JsonPrimitive -> {
                    result[k] = if (v.isString) v.content else v.content.toBooleanStrictOrNull() ?: v.content.toDoubleOrNull() ?: v.content
                }

                else -> {
                    result[k] = v.toString()
                }
            }
        }
        return result
    }

    private fun resolveEmbeddingModelName(
        configuredModel: String,
        embeddingApiKey: String?,
        embeddingModelOverride: EmbeddingModel?,
    ): String {
        if (embeddingModelOverride != null || embeddingApiKey.isNullOrBlank()) {
            return configuredModel
        }
        return if (configuredModel == DEFAULT_LOCAL_EMBEDDING_MODEL) {
            logger.info {
                "Using $DEFAULT_OPENAI_EMBEDDING_MODEL for OpenAI embeddings instead of local default $DEFAULT_LOCAL_EMBEDDING_MODEL"
            }
            DEFAULT_OPENAI_EMBEDDING_MODEL
        } else {
            configuredModel
        }
    }

    private fun resolveExpectedVectorDimension(
        modelName: String,
        embeddingApiKey: String?,
    ): Int? =
        if (embeddingApiKey.isNullOrBlank()) {
            dimension ?: DEFAULT_HASH_DIMENSION
        } else {
            OPENAI_EMBEDDING_DIMENSIONS[modelName]
        }
}
