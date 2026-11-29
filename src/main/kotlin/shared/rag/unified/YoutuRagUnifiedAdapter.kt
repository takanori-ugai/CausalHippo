package shared.rag.unified

import com.youtu.graphrag.server.api.GraphConstructionService
import com.youtu.graphrag.server.api.QuestionAnsweringService
import com.youtu.graphrag.server.api.contracts.QuestionResponse
import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.graph.DatasetArtifacts
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.retriever.IrcotPromptSource
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import shared.rag.spi.persistence.GraphEdgeRecord
import shared.rag.spi.persistence.GraphNodeRecord
import shared.rag.spi.persistence.GraphSnapshot
import shared.rag.spi.persistence.KvSnapshot
import shared.rag.spi.persistence.PersistenceSession
import tools.jackson.core.type.TypeReference
import tools.jackson.databind.ObjectMapper
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import java.nio.file.Path
import java.time.Instant
import java.util.concurrent.ConcurrentHashMap
import kotlin.io.path.createDirectories
import kotlin.io.path.deleteIfExists
import kotlin.io.path.exists
import kotlin.io.path.isDirectory

/**
 * Unified adapter for youtuRAG.
 */
class YoutuRagUnifiedAdapter(
    private val config: ConfigManager,
    private val datasetName: String = "demo",
    private val rootDir: Path = Path.of("."),
    private val ircotPromptSource: IrcotPromptSource = IrcotPromptSource.MAIN,
    private val persistenceSession: PersistenceSession? = null,
    private val useUnifiedSpiForRetrievalAndIndex: Boolean = false,
    private val persistenceNamespacePrefix: String = "youturag",
) : UnifiedRag {
    init {
        require(datasetName.matches(Regex("[A-Za-z0-9_-]+"))) { "Invalid dataset name" }
    }

    val capabilities: RagCapabilities = CAPABILITIES
    private val mapper = jacksonObjectMapper()
    private val graphService = GraphConstructionService(config = config, rootDir = rootDir)
    private val qaService =
        QuestionAnsweringService(
            config = config,
            rootDir = rootDir,
            ircotPromptSource = ircotPromptSource,
        )
    private val unifiedSpiEnabled = useUnifiedSpiForRetrievalAndIndex && persistenceSession != null
    private val hydratedDatasets = ConcurrentHashMap.newKeySet<String>()

    override fun upsert(data: String) = upsert(listOf(data))

    override fun upsert(data: Collection<String>) {
        val selectedDataset = datasetName
        val documents = data.mapIndexedNotNull { index, text -> text.takeIf { it.isNotBlank() }?.let { index to it } }
        if (documents.isEmpty()) return

        val payload =
            documents.map { (index, text) ->
                mapOf(
                    "title" to "document_$index",
                    "text" to text,
                )
            }
        graphService.constructGraph(selectedDataset, mapper.writerWithDefaultPrettyPrinter().writeValueAsBytes(payload))
        if (unifiedSpiEnabled) syncUnifiedSpiFromLocal(selectedDataset)
    }

    override suspend fun aupsert(data: String) = upsert(data)

    override suspend fun aupsert(data: Collection<String>) = upsert(data)

    override fun drop() {
        val selectedDataset = datasetName
        graphService.clearCacheFiles(selectedDataset)
        corpusPath(selectedDataset).deleteIfExists()
        if (unifiedSpiEnabled) clearUnifiedSpiState(selectedDataset)
    }

    override suspend fun adrop() = drop()

    override fun saveGraph(path: String) {
        val target = Path.of(path)
        val selectedDataset = datasetName
        ensureLocalStateHydratedFromSpi(selectedDataset)
        if (!target.exists()) target.createDirectories()
        require(target.isDirectory()) { "saveGraph path must be a directory: $target" }
        val files = localFiles(selectedDataset)
        val snapshot = readFiles(files)
        validateSnapshot(snapshot)
        publishSnapshot(archiveFiles(target, selectedDataset), snapshot + ("snapshot_version" to "1"))
        if (unifiedSpiEnabled) {
            syncUnifiedSpiFromLocal(selectedDataset)
            runBlocking {
                val checkpointPath = "$path.unified_spi"
                persistenceSession?.checkpoint(checkpointPath)
                persistenceSession?.kv(metadataNamespace(selectedDataset))?.put("lastCheckpointPath", checkpointPath)
            }
        }
    }

    override suspend fun asaveGraph(path: String) = saveGraph(path)

    override fun loadGraph(path: String) {
        val source = Path.of(path)
        require(source.exists() && source.isDirectory()) { "loadGraph path must be an existing directory: $source" }

        val selectedDataset = datasetName
        val archive = readFiles(archiveFiles(source, selectedDataset))
        archive["snapshot_version"]?.let { require(it == "1") { "Unsupported YoutuRAG snapshot version: $it" } }
        val snapshot = archive - "snapshot_version"
        if ("graph_json" !in snapshot && "snapshot_version" !in archive) {
            Files.newDirectoryStream(source, "*_new.json").use { others ->
                require(!others.iterator().hasNext()) { "No graph for dataset $selectedDataset in $source" }
            }
        }
        val checkpointPath = "$path.unified_spi"
        val hasCheckpoint = unifiedSpiEnabled && Files.isRegularFile(Path.of(checkpointPath).resolve("manifest.json"))
        val restoreFromCheckpoint = hasCheckpoint && "graph_json" !in snapshot
        if (!restoreFromCheckpoint && snapshot.isNotEmpty()) validateSnapshot(snapshot)
        if (hasCheckpoint) runBlocking { persistenceSession?.restore(checkpointPath) }
        if (restoreFromCheckpoint) {
            ensureLocalStateHydratedFromSpi(selectedDataset, force = true)
        } else if (archive.isNotEmpty()) {
            publishSnapshot(localFiles(selectedDataset, forWriting = true), snapshot, preserveMissingSchema = true)
            if (unifiedSpiEnabled) syncUnifiedSpiFromLocal(selectedDataset)
        }
    }

    override suspend fun aloadGraph(path: String) = loadGraph(path)

    override fun inspectGraph(): Map<String, Any?> {
        val selectedDataset = datasetName
        ensureLocalStateHydratedFromSpi(selectedDataset)
        val normalized = normalizeInspectionFromVisualization(selectedDataset)
        if (unifiedSpiEnabled) syncUnifiedSpiFromLocal(selectedDataset)
        return normalized
    }

    override suspend fun ainspectGraph(): Map<String, Any?> = inspectGraph()

    override fun query(
        query: String,
        param: UnifiedQuery,
    ): UnifiedResponse = runBlocking { aquery(query, param) }

    override suspend fun aquery(
        query: String,
        param: UnifiedQuery,
    ): UnifiedResponse {
        if (!param.includeAnswer && !param.includeContext && !param.includeReferences && !param.includeFollowUps) {
            return UnifiedResponse(
                metadata =
                    buildMetadata(
                        ragId = RagId.YOUTU_RAG,
                        modeUsed = modeFor(param.mode),
                        unsupported = collectUnsupported(param, capabilities),
                        extra = mapOf("datasetName" to effectiveDatasetName(param)),
                    ),
            )
        }

        require(query.isNotBlank()) { "Question must not be blank" }
        val effectiveMode = modeFor(param.mode)
        val selectedDataset = effectiveDatasetName(param)
        ensureLocalStateHydratedFromSpi(selectedDataset)
        val requestConfig =
            config.withOverrides(
                mapOf(
                    "triggers" to mapOf("mode" to effectiveMode),
                    "retrieval" to mapOf("topK" to param.coercedTopK(), "topKFilter" to param.coercedTopK()),
                ),
            )
        val result = qaService.withConfig(requestConfig).answerQuestion(datasetName = selectedDataset, question = query)
        if (unifiedSpiEnabled) syncUnifiedSpiFromLocal(selectedDataset)
        return result.toUnifiedResponse(param, effectiveMode, collectUnsupported(param, capabilities), selectedDataset)
    }

    private fun effectiveDatasetName(query: UnifiedQuery): String =
        query.stringExtra("datasetName") ?: query.stringExtra("dataset") ?: datasetName

    private fun QuestionResponse.toUnifiedResponse(
        query: UnifiedQuery,
        modeUsed: String,
        unsupported: List<String>,
        selectedDataset: String,
    ): UnifiedResponse {
        val context = if (query.includeContext) textContextItems(retrievedChunks) else emptyList()
        val references = if (query.includeReferences) textReferences(retrievedTriples) else emptyList()
        val followUps =
            if (query.includeFollowUps) {
                subQuestions
                    .mapNotNull { row -> row["sub-question"]?.trim() }
                    .filter { it.isNotBlank() }
            } else {
                emptyList()
            }

        return UnifiedResponse(
            answer = answer.takeIf { query.includeAnswer && it.isNotBlank() },
            context = context,
            references = references,
            followUpQueries = followUps,
            metadata =
                buildMetadata(
                    ragId = RagId.YOUTU_RAG,
                    modeUsed = modeUsed,
                    unsupported = unsupported,
                    extra =
                        mapOf(
                            "datasetName" to selectedDataset,
                            "answerStatus" to answerStatus,
                            "subQuestionCount" to subQuestions.size,
                            "retrievedTriplesCount" to retrievedTriples.size,
                            "retrievedChunksCount" to retrievedChunks.size,
                            "reasoningStepCount" to reasoningSteps.size,
                        ),
                ),
            raw = this,
        )
    }

    private fun graphPath(selectedDataset: String): Path = resolvePath(config.output.graphsDir).resolve("${selectedDataset}_new.json")

    private fun chunksPath(selectedDataset: String): Path = resolvePath(config.output.chunksDir).resolve("$selectedDataset.txt")

    private fun corpusPath(selectedDataset: String): Path = rootDir.resolve("data/uploaded/$selectedDataset/corpus.json")

    private fun resolvePath(configuredPath: String): Path {
        val candidate = Path.of(configuredPath)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }

    private fun localFiles(
        dataset: String,
        forWriting: Boolean = false,
    ): Map<String, Path> {
        val localSchema = rootDir.resolve("schemas/$dataset.json")
        val schema =
            if (forWriting || localSchema.exists()) {
                localSchema
            } else {
                config.configuredSchema(dataset, rootDir) ?: rootDir.resolve("schemas/demo.json")
            }
        return mapOf(
            "graph_json" to graphPath(dataset),
            "chunks_text" to chunksPath(dataset),
            "corpus_json" to corpusPath(dataset),
            "schema_json" to schema,
        )
    }

    private fun archiveFiles(
        directory: Path,
        dataset: String,
    ): Map<String, Path> =
        mapOf(
            "graph_json" to directory.resolve("${dataset}_new.json"),
            "chunks_text" to directory.resolve("$dataset.txt"),
            "corpus_json" to directory.resolve("corpus.json"),
            "schema_json" to directory.resolve("schemas/$dataset.json"),
            "snapshot_version" to directory.resolve("$dataset.snapshot-version"),
        )

    private fun readFiles(paths: Map<String, Path>): Map<String, String> =
        DatasetArtifacts.read(paths.getValue("graph_json")) {
            paths.filterValues(Files::exists).mapValues { (_, path) -> Files.readString(path) }
        }

    private fun validateSnapshot(snapshot: Map<String, String>) {
        snapshot["graph_json"]?.let {
            requireNotNull(mapper.readValue(it, object : TypeReference<List<GraphRelationship>?>() {})) { "Invalid YoutuRAG graph" }
        }
        snapshot["schema_json"]?.let { require(mapper.readTree(it).isObject) { "Invalid YoutuRAG schema" } }
        snapshot["corpus_json"]?.let {
            val corpus = mapper.readTree(it)
            require(corpus.isArray || corpus.isObject || corpus.isString) { "Invalid YoutuRAG corpus" }
        }
        require("chunks_text" !in snapshot || "graph_json" in snapshot) { "Snapshot has chunks without a graph" }
    }

    private fun publishSnapshot(
        paths: Map<String, Path>,
        snapshot: Map<String, String>,
        preserveMissingSchema: Boolean = false,
    ) {
        val data = linkedMapOf<Path, ByteArray?>()
        for ((key, path) in paths) {
            if (preserveMissingSchema && key == "schema_json" && key !in snapshot) continue
            val content = if (key == "chunks_text" && "graph_json" in snapshot) snapshot[key].orEmpty() else snapshot[key]
            data[path] = content?.encodeToByteArray()
        }
        DatasetArtifacts.publishFiles(paths.getValue("graph_json"), data)
    }

    private fun ensureLocalStateHydratedFromSpi(
        selectedDataset: String,
        force: Boolean = false,
    ) {
        if (!unifiedSpiEnabled) return
        if (!force && selectedDataset in hydratedDatasets) return
        val session = persistenceSession ?: return
        val files = session.kv(filesNamespace(selectedDataset)).snapshot().entries
        if (files.isEmpty() && !force) return
        val paths = localFiles(selectedDataset, forWriting = true)
        val snapshot = files.mapNotNull { (key, value) -> (value as? String)?.let { key to it } }.toMap()
        val graph = paths.getValue("graph_json")
        if (force) {
            validateSnapshot(snapshot)
            publishSnapshot(paths, snapshot, preserveMissingSchema = true)
            hydratedDatasets += selectedDataset
            return
        }
        DatasetArtifacts.read(graph) {
            val incomplete = !graph.exists() || !paths.getValue("chunks_text").exists()
            if (incomplete && "graph_json" in snapshot) {
                validateSnapshot(snapshot)
                publishSnapshot(paths, snapshot, preserveMissingSchema = true)
            } else {
                val missing =
                    paths
                        .filter { (key, path) ->
                            key in setOf("corpus_json", "schema_json") && !path.exists() && key in snapshot
                        }.map { (key, path) -> path to snapshot.getValue(key).encodeToByteArray() }
                        .toMap()
                if (missing.isNotEmpty()) DatasetArtifacts.publishFiles(graph, missing)
            }
        }
        hydratedDatasets += selectedDataset
    }

    private fun syncUnifiedSpiFromLocal(selectedDataset: String) {
        val session = persistenceSession ?: return

        val graphFile = graphPath(selectedDataset)
        DatasetArtifacts.read(graphFile) {
            val fileEntries = readFiles(localFiles(selectedDataset))
            session.kv(filesNamespace(selectedDataset)).restore(KvSnapshot(entries = fileEntries))
            val snapshot = toGraphSnapshot(normalizeInspectionFromVisualization(selectedDataset))
            session.graph(graphNamespace(selectedDataset)).restore(snapshot)
            session.kv(metadataNamespace(selectedDataset)).putAll(
                mapOf(
                    "datasetName" to selectedDataset,
                    "updatedAt" to Instant.now().toString(),
                    "persistenceBackend" to session.backendId,
                    "nodeCount" to snapshot.metadata.getValue("nodeCount"),
                    "edgeCount" to snapshot.metadata.getValue("edgeCount"),
                ),
            )
        }
        hydratedDatasets += selectedDataset
    }

    private fun clearUnifiedSpiState(selectedDataset: String) {
        val session = persistenceSession ?: return
        session.graph(graphNamespace(selectedDataset)).restore(GraphSnapshot())
        session.kv(filesNamespace(selectedDataset)).restore(KvSnapshot())
        session.kv(metadataNamespace(selectedDataset)).restore(KvSnapshot())
        hydratedDatasets.remove(selectedDataset)
    }

    private fun normalizeInspectionFromVisualization(selectedDataset: String): Map<String, Any?> {
        val visualization = graphService.loadGraphVisualization(selectedDataset)
        val raw = jsonObjectToMap(visualization)
        val nodes = (raw["nodes"] as? List<*>)?.map { asStringMap(it) } ?: emptyList()
        val links = (raw["links"] as? List<*>)?.map { asStringMap(it) } ?: emptyList()
        val edges =
            links.map { link ->
                mapOf(
                    "source" to link["source"]?.toString().orEmpty(),
                    "target" to link["target"]?.toString().orEmpty(),
                    "relation" to (link["name"]?.toString() ?: ""),
                    "weight" to link["value"],
                )
            }
        val stats = asStringMap(raw["stats"])
        val metadata =
            mutableMapOf<String, Any?>(
                "datasetName" to selectedDataset,
                "nodeCount" to (stats["total_nodes"] ?: nodes.size),
                "edgeCount" to (stats["total_edges"] ?: edges.size),
            )
        if (unifiedSpiEnabled) {
            metadata["persistenceBackend"] = persistenceSession?.backendId
            metadata["unifiedSpiEnabled"] = true
        }
        return normalizeGraphInspection(
            mapOf(
                "nodes" to nodes,
                "edges" to edges,
                "metadata" to metadata,
            ),
        )
    }

    private fun graphNamespace(selectedDataset: String): String = "${namespaceBase(selectedDataset)}_graph"

    private fun filesNamespace(selectedDataset: String): String = "${namespaceBase(selectedDataset)}_files"

    private fun metadataNamespace(selectedDataset: String): String = "${namespaceBase(selectedDataset)}_metadata"

    private fun namespaceBase(selectedDataset: String): String {
        val safeDataset = selectedDataset.replace(Regex("[^A-Za-z0-9._-]"), "_")
        return "${persistenceNamespacePrefix}_$safeDataset"
    }

    private fun toGraphSnapshot(normalized: Map<String, Any?>): GraphSnapshot {
        val nodes =
            (normalized["nodes"] as? List<*>).orEmpty().mapNotNull { raw ->
                val row = asStringMap(raw)
                val id = row["id"]?.toString()?.trim().orEmpty()
                if (id.isBlank()) null else GraphNodeRecord(id = id, data = row - "id")
            }
        val edges =
            (normalized["edges"] as? List<*>).orEmpty().mapNotNull { raw ->
                val row = asStringMap(raw)
                val source = row["source"]?.toString()?.trim().orEmpty()
                val target = row["target"]?.toString()?.trim().orEmpty()
                if (source.isBlank() || target.isBlank()) {
                    null
                } else {
                    GraphEdgeRecord(source = source, target = target, data = row - setOf("source", "target"))
                }
            }
        return GraphSnapshot(
            nodes = nodes,
            edges = edges,
            metadata = asStringMap(normalized["metadata"]),
        )
    }

    @Suppress("UNCHECKED_CAST")
    private fun jsonObjectToMap(value: JsonObject?): Map<String, Any?> {
        if (value == null) return emptyMap()
        return jsonElementToAny(value) as? Map<String, Any?> ?: emptyMap()
    }

    private fun jsonElementToAny(element: JsonElement): Any? =
        when (element) {
            JsonNull -> {
                null
            }

            is JsonObject -> {
                element.entries.associate { (k, v) -> k to jsonElementToAny(v) }
            }

            is JsonArray -> {
                element.map { jsonElementToAny(it) }
            }

            is JsonPrimitive -> {
                when {
                    element.isString -> element.content
                    element.content == "true" -> true
                    element.content == "false" -> false
                    element.content.toLongOrNull() != null -> element.content.toLong()
                    element.content.toDoubleOrNull() != null -> element.content.toDouble()
                    else -> element.content
                }
            }
        }

    private fun modeFor(mode: UnifiedMode): String =
        when (mode) {
            UnifiedMode.BASIC,
            UnifiedMode.LOCAL,
            UnifiedMode.NAIVE,
            UnifiedMode.BYPASS,
            -> "noagent"

            else -> "agent"
        }

    companion object {
        val CAPABILITIES =
            RagCapabilities(
                supportedModes = UnifiedMode.entries.toSet() - UnifiedMode.MIX,
                supportsStreaming = false,
                supportsGraphPaths = false,
                supportsFollowUpQueries = true,
                supportsReferences = true,
            )
    }
}
