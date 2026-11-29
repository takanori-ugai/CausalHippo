package com.microsoft.graphrag.index

import com.microsoft.graphrag.logger.ProgressHandler
import com.microsoft.graphrag.logger.progressTicker
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.openai.OpenAiEmbeddingModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.time.Duration

/**
 * Generates embeddings for document chunks and entities.
 *
 * @property embeddingModel Embedding model used for vector generation.
 */
class EmbedWorkflow(
    private val embeddingModel: EmbeddingModel,
) {
    /**
     * Produce vector embeddings for the given document chunks using the workflow's embedding model.
     *
     * Processes each chunk in an IO dispatcher, reporting progress via the optional handler and
     * associating each successfully computed vector with its chunk id.
     *
     * @param chunks The document chunks to embed.
     * @param progress Optional progress handler that receives periodic updates during embedding.
     * @param description Description passed to the progress ticker for display or logging.
     * @return A list of `TextEmbedding` objects, one per chunk.
     * @throws IllegalStateException if any chunk fails to embed.
     */
    suspend fun embedChunks(
        chunks: List<DocumentChunk>,
        progress: ProgressHandler? = null,
        description: String = "embed chunks progress: ",
    ): List<TextEmbedding> =
        withContext(Dispatchers.IO) {
            val ticker = progressTicker(progress, chunks.size, description)
            val results =
                chunks.map { chunk ->
                    val vector = embed(chunk.text, "chunk ${chunk.id}")
                    ticker()
                    TextEmbedding(chunkId = chunk.id, vector = vector)
                }
            ticker.done()
            check(results.size == chunks.size) {
                "Text embedding incomplete: ${results.size}/${chunks.size} chunks succeeded"
            }
            results
        }

    /**
     * Produces vector embeddings for the provided entities' names.
     *
     * @param entities The entities to embed; each entity's `name` is used to compute its embedding.
     * @param progress Optional progress handler called as each embedding completes.
     * @param description Human-readable description forwarded to the progress ticker.
     * @return A list of EntityEmbedding objects pairing each `entityId` with its embedding vector.
     * @throws IllegalStateException if any entity fails to embed.
     */
    suspend fun embedEntities(
        entities: List<Entity>,
        progress: ProgressHandler? = null,
        description: String = "embed entities progress: ",
    ): List<EntityEmbedding> =
        withContext(Dispatchers.IO) {
            val ticker = progressTicker(progress, entities.size, description)
            val results =
                entities.map { entity ->
                    val vector = embed(entity.name, "entity ${entity.id}")
                    ticker()
                    EntityEmbedding(entityId = entity.id, vector = vector)
                }
            ticker.done()
            check(results.size == entities.size) {
                "Entity embedding incomplete: ${results.size}/${entities.size} entities succeeded"
            }
            results
        }

    private fun embed(
        text: String,
        item: String,
    ): List<Double> =
        try {
            embeddingModel
                .embed(text)
                .content()
                .vector()
                .map { it.toDouble() }
        } catch (error: CancellationException) {
            throw error
        } catch (error: RuntimeException) {
            throw IllegalStateException("GraphRAG embedding failed for $item", error)
        }
}

/**
 * Creates an OpenAI-backed EmbeddingModel configured with the given API key and model name.
 *
 * When [modelName] is left at its default, the `OPENAI_EMBEDDING_MODEL`/`EMBEDDING_MODEL`
 * environment variables select the model (e.g. "nomic-embed-text" for Ollama runs). When
 * `OPENAI_API_BASE`/`LLM_BASE_URL` is set, requests go to that OpenAI-compatible endpoint
 * instead of the public OpenAI API.
 *
 * @param apiKey The OpenAI API key used to authenticate requests.
 * @param modelName The embedding model identifier to use (default: env override or
 *        "text-embedding-3-small").
 * @return An EmbeddingModel instance that sends embedding requests to the specified OpenAI model.
 */
fun defaultEmbeddingModel(
    apiKey: String,
    modelName: String = openAiModelName("text-embedding-3-small", "OPENAI_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
): EmbeddingModel {
    val builder =
        OpenAiEmbeddingModel
            .builder()
            .apiKey(apiKey)
            .modelName(modelName)
            .timeout(Duration.ofSeconds(openAiTimeoutSeconds()))
            .maxRetries(openAiMaxRetries())
    openAiBaseUrl()?.let { builder.baseUrl(it) }
    return builder.build()
}

private fun openAiTimeoutSeconds(): Long {
    val isOllama = openAiBaseUrl()?.contains(":11434") == true
    val name = if (isOllama) "OLLAMA_TIMEOUT_SECONDS" else "OPENAI_TIMEOUT_SECONDS"
    val default = if (isOllama) 300L else 120L
    return System.getenv(name)?.toLongOrNull()?.takeIf { it > 0 } ?: default
}

private fun openAiMaxRetries(): Int {
    val isOllama = openAiBaseUrl()?.contains(":11434") == true
    val name = if (isOllama) "OLLAMA_CLIENT_MAX_RETRIES" else "OPENAI_CLIENT_MAX_RETRIES"
    return System.getenv(name)?.toIntOrNull()?.coerceIn(0, 10) ?: 3
}
