package lightrag.core

import dev.langchain4j.model.embedding.EmbeddingModel
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.buildTestLightRag
import lightrag.services.IngestionService
import lightrag.services.QueryService
import lightrag.utils.computeMd5
import org.junit.Test
import shared.rag.spi.persistence.InMemoryPersistenceBackend
import shared.rag.spi.persistence.PersistenceManifest
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import kotlin.test.assertEquals
import kotlin.test.assertFails
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LightCheckpointTest {
    @Test
    fun `native checkpoint restores evidence embeddings and document ownership across restarts`() =
        runBlocking {
            val dir = Files.createTempDirectory("light-native-").toFile()
            try {
                val source = buildTestLightRag(mockk(), TestEmbeddings.mockEmbeddingModel(), dir.resolve("source"))
                val stores = source.storageManager
                val vector = listOf(0.25f, 0.75f)
                stores.fullDocs.upsert(mapOf("d" to mapOf("content" to "full document")))
                stores.docStatusStorage.upsert(
                    mapOf("d" to mapOf("status" to "processed", "chunks_list" to listOf("c"), "chunks_count" to 1)),
                )
                stores.textChunks.upsert(
                    mapOf(
                        "c" to mapOf("content" to "linked evidence", "file_path" to "doc.txt"),
                        "free" to mapOf("content" to "unlinked"),
                    ),
                )
                stores.chunkEntityRelationGraph.upsertNode("A", mapOf("source_id" to "c", "description" to "descriptor"))
                stores.entitiesVdb.upsert(mapOf(computeMd5("A") to mapOf("entity_name" to "A", "content" to "A", "vector" to vector)))
                stores.chunksVdb.upsert(mapOf("c" to mapOf("content" to "linked evidence", "vector" to vector)))
                val file = dir.resolve("index.json")
                source.asaveGraph(file.path)
                val targetDir = dir.resolve("target")
                val target = buildTestLightRag(mockk(), mockk<EmbeddingModel>(), targetDir)
                target.aloadGraph(file.path)
                val fresh = buildTestLightRag(mockk(), mockk<EmbeddingModel>(), targetDir).storageManager
                fresh.initialize()
                assertEquals(vector, fresh.chunksVdb.getVectorsByIds(listOf("c"))["c"])
                assertEquals(vector, fresh.entitiesVdb.getVectorsByIds(listOf(computeMd5("A")))[computeMd5("A")])
                assertEquals("unlinked", fresh.textChunks.getById("free")?.get("content"))
                assertEquals("doc.txt", fresh.textChunks.getById("c")?.get("file_path"))
                assertEquals("c", fresh.chunkEntityRelationGraph.getNode("A")?.get("source_id"))
                assertEquals(listOf("c"), fresh.docStatusStorage.getById("d")?.get("chunks_list"))
                assertEquals("full document", fresh.fullDocs.getById("d")?.get("content"))
                file.writeText("""{"nodes":[{}],"edges":[]}""")
                assertFails { target.aloadGraph(file.path) }
                assertNotNull(target.storageManager.textChunks.getById("c"))
                assertEquals("success", target.deleteByDocId("d")["status"])
                assertNull(target.storageManager.fullDocs.getById("d"))
            } finally {
                dir.deleteRecursively()
            }
        }

    @Test
    fun `checkpoint saves current SPI records and failed restore retains the active session`() =
        runBlocking {
            val root = Files.createTempDirectory("light-spi-").toFile()
            try {
                InMemoryPersistenceBackend().open().use { session ->
                    val stores =
                        buildTestLightRag(
                            mockk(),
                            TestEmbeddings.mockEmbeddingModel(default = listOf(1f, 0f)),
                            root.resolve("store"),
                        ).storageManager
                    val vector = listOf(0.25f, 0.75f)
                    stores.fullDocs.upsert(mapOf("d" to mapOf("content" to "source document")))
                    stores.docStatusStorage.upsert(mapOf("d" to mapOf("status" to "processed")))
                    stores.textChunks.upsert(mapOf("owned" to mapOf("content" to "source", "file_path" to "d.txt", "full_doc_id" to "d")))
                    stores.chunksVdb.upsert(mapOf("owned" to mapOf("vector" to vector, "content" to "source")))
                    stores.chunkEntityRelationGraph.upsertNode("A", mapOf("source_id" to "owned"))
                    stores.chunkEntityRelationGraph.upsertNode("B", mapOf("source_id" to "owned"))
                    stores.chunkEntityRelationGraph.upsertEdge("A", "B", mapOf("source_id" to "owned"))
                    val rag =
                        LightRAG(
                            mockk<IngestionService>(),
                            mockk<QueryService>(),
                            stores,
                            persistenceSession = session,
                            useUnifiedSpiForRetrievalAndIndex = true,
                        )
                    session.kv("lightrag_chunks").put("external", mapOf("content" to "published only"))
                    val checkpoint = root.resolve("checkpoint")
                    checkpoint.mkdirs()
                    val otherFile = checkpoint.resolve("notes.txt").apply { writeText("keep") }
                    rag.asaveGraph(checkpoint.path)
                    assertEquals("keep", otherFile.readText())
                    session.kv("lightrag_chunks").delete("external")
                    rag.aloadGraph(checkpoint.path)
                    assertEquals("published only", stores.textChunks.getById("external")?.get("content"))
                    assertEquals(vector, stores.chunksVdb.getVectorsByIds(listOf("owned"))["owned"])
                    assertEquals("source document", stores.fullDocs.getById("d")?.get("content"))
                    assertEquals("processed", stores.docStatusStorage.getById("d")?.get("status"))
                    assertNotNull(stores.chunkEntityRelationGraph.getEdge("A", "B"))
                    val manifest = jacksonObjectMapper().readValue(checkpoint.resolve("manifest.json"), PersistenceManifest::class.java)
                    assertTrue(checkpoint.resolve(manifest.kv.single { it.namespace == "lightrag_chunks" }.payloadPath).delete())
                    assertFails { rag.aloadGraph(checkpoint.path) }
                    assertNotNull(session.kv("lightrag_chunks").get("external"))
                    assertEquals("published only", stores.textChunks.getById("external")?.get("content"))
                }
            } finally {
                root.deleteRecursively()
            }
        }
}
