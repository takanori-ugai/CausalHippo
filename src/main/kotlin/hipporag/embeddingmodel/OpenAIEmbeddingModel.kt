package hipporag.embeddingmodel

import com.openai.client.OpenAIClient
import com.openai.models.embeddings.EmbeddingCreateParams
import hipporag.utils.normalizeVector

internal class OpenAIEmbeddingModel(
    private val client: OpenAIClient,
    private val modelName: String,
    private val batchSize: Int,
) : BaseEmbeddingModel {
    override fun batchEncode(
        texts: List<String>,
        instruction: String?,
        norm: Boolean,
    ): Array<DoubleArray> =
        texts
            .chunked(batchSize)
            .flatMap { batch ->
                // The Python OpenAI adapter sends only the text, including for query-to-fact linking.
                val input = if (instruction == null) batch else batch.map { it.replace('\n', ' ').ifEmpty { " " } }
                val request =
                    EmbeddingCreateParams
                        .builder()
                        .model(modelName)
                        .inputOfArrayOfStrings(input)
                        .encodingFormat(EmbeddingCreateParams.EncodingFormat.FLOAT)
                        .build()
                val rows =
                    client
                        .embeddings()
                        .create(request)
                        .data()
                        .sortedBy { it.index() }
                check(rows.size == input.size) { "Expected ${input.size} embeddings, received ${rows.size}" }
                rows.mapIndexed { index, row ->
                    check(row.index() == index.toLong()) { "Unexpected embedding index ${row.index()} at position $index" }
                    val values = row.embedding()
                    val vector = DoubleArray(values.size) { values[it].toDouble() }
                    if (norm) normalizeVector(vector) else vector
                }
            }.toTypedArray()
}
