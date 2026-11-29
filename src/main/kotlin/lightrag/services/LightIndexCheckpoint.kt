package lightrag.services

import lightrag.core.types.BaseKVStorage

internal typealias StoredRows = Map<String, Map<String, Any>>

/** JSON checkpoint retaining the legacy nodes/edges projection for graph inspection. */
internal data class LightIndexCheckpoint(
    val formatVersion: Int,
    val nodes: List<Map<String, String>>,
    val edges: List<Map<String, String>>,
    val metadata: Map<String, Any>,
    val chunks: StoredRows,
    val entities: StoredRows,
    val relations: StoredRows,
    val chunkVectors: StoredRows,
    val entityVectors: StoredRows,
    val relationVectors: StoredRows,
    val documents: StoredRows,
    val statuses: StoredRows,
    val graphOnly: Boolean,
) {
    suspend fun restore(stores: StorageManager) {
        require(formatVersion == 2) { "Unsupported LightRAG checkpoint version: $formatVersion" }
        val nodeMap = nodes.associateBy { it.getValue("entity_id") }
        val edgeMap = edges.associate { (it.getValue("source") to it.getValue("target")) to (it - "source" - "target") }
        require(nodeMap.size == nodes.size && edgeMap.size == edges.size) { "Duplicate LightRAG graph records" }
        for (vectors in listOf(chunkVectors, entityVectors, relationVectors)) {
            var dimension: Int? = null
            for ((id, row) in vectors) {
                val vector = row["vector"] as? List<*>
                require(!vector.isNullOrEmpty() && vector.all { it is Number && it.toFloat().isFinite() }) {
                    "Invalid embedding for $id"
                }
                require(dimension == null || dimension == vector.size) { "Inconsistent embedding dimension for $id" }
                dimension = vector.size
            }
        }
        DerivedIndex(nodeMap, edgeMap, chunks, entities, relations, chunkVectors, entityVectors, relationVectors).restore(stores)
        replaceRows(stores.fullDocs, documents)
        replaceRows(stores.docStatusStorage, statuses)
        stores.graphOnlyImport = graphOnly
        stores.persist()
    }

    companion object {
        suspend fun capture(stores: StorageManager): LightIndexCheckpoint {
            val index = DerivedIndex.capture(stores, emptySet())
            return LightIndexCheckpoint(
                2,
                index.nodes.map { (id, row) -> row + ("id" to id) },
                index.edges.map { (pair, row) -> row + mapOf("source" to pair.first, "target" to pair.second) },
                mapOf("nodeCount" to index.nodes.size, "edgeCount" to index.edges.size),
                index.chunks,
                index.entities,
                index.relations,
                index.chunkVectors,
                index.entityVectors,
                index.relationVectors,
                snapshotRows(stores.fullDocs),
                snapshotRows(stores.docStatusStorage),
                stores.graphOnlyImport,
            )
        }
    }
}

internal suspend fun snapshotRows(store: BaseKVStorage): StoredRows {
    val ids = checkNotNull(store.keys()) { "Cannot enumerate ${store.namespace} for a checkpoint" }
    return ids.associateWith { id -> checkNotNull(store.getById(id)) { "Missing ${store.namespace} record $id" } }
}

internal suspend fun replaceRows(
    store: BaseKVStorage,
    rows: StoredRows,
) {
    val result = store.drop()
    check(result["status"] == "success") { "Could not clear ${store.namespace}" }
    if (rows.isNotEmpty()) store.upsert(rows)
}
