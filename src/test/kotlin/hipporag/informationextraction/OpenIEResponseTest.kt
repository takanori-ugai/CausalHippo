package hipporag.informationextraction

import hipporag.llm.BaseLLM
import hipporag.utils.EmbeddingRow
import hipporag.utils.LlmResult
import io.mockk.every
import io.mockk.mockk
import kotlin.test.Test
import kotlin.test.assertEquals

class OpenIEResponseTest {
    @Test
    fun onlineAndOfflineExtractionRecoverTruncatedEntitiesAndFilterMalformedTriples() {
        val llm = mockk<BaseLLM>()
        val rows = mapOf("p" to EmbeddingRow("p", "Ada visits Paris."))
        for (extractor in listOf(OpenIE(llm), VllmOfflineOpenIE(llm))) {
            every { llm.infer(any()) } returnsMany
                listOf(
                    LlmResult("""{"named_entities":[" Ada ","Paris","",null,{}]""", mapOf("finish_reason" to "length")),
                    LlmResult("""[null,["bad"],["Ada",null,"Paris"],["Ada"," visits ","Paris"]]""", emptyMap()),
                )
            val (entities, triples) = extractor.batchOpenie(rows)
            assertEquals(listOf("Ada", "Paris"), entities.getValue("p").uniqueEntities)
            assertEquals(listOf(listOf("Ada", "visits", "Paris")), triples.getValue("p").triples)
        }
    }
}
