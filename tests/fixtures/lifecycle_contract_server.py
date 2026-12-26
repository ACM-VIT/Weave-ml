"""Loopback lifecycle wire fixture: real routes, CAS, local Qdrant and retrieval.

Only the encoder and distributed lease are replaced with deterministic local
boundaries. No network model, Redis, product database or GitHub is contacted.
"""
import os
import signal
import socket
import uuid
from contextlib import ExitStack, nullcontext

os.environ['V2_REPOSITORY_LIFECYCLE_POLICY'] = 'verified-status-v1'
os.environ['INTERNAL_API_SECRET'] = 'local-contract-secret'
os.environ['APP_ENV'] = 'development'

import uvicorn
from qdrant_client import QdrantClient, models
from api import v2
from api.main import app
from embedding.embedding_pipeline import RepositoryEmbeddingPipeline
from embedding.qdrant_store import QdrantRepositoryStore
from retrieval.v2_retriever import QdrantV2Retriever
from config import REPOSITORY_EMBEDDING_DIM

class Encoder:
    def embed_texts(self, texts, *, normalize=True):
        return [[1.0] + [0.0] * (REPOSITORY_EMBEDDING_DIM - 1) for _ in texts]

class Lock:
    def assert_owned(self):
        pass


def serve():
    # Embedded Qdrant does not implement payload indexes. For index validation
    # opt in to a disposable loopback server, never the application's URL.
    port = os.environ.get("WEAVE_LIFECYCLE_QDRANT_PORT")
    with ExitStack() as resources:
        if port is None:
            from tests.test_v2_summary_contract import _qdrant_store

            client, store = _qdrant_store()
            resources.callback(client.close)
        else:
            if not port.isdecimal() or not 1 <= int(port) <= 65535:
                raise ValueError("Expected a disposable loopback Qdrant port")
            client = QdrantClient(url=f"http://127.0.0.1:{int(port)}")
            resources.callback(client.close)
            store = QdrantRepositoryStore(
                client=client, collection_name=f"lifecycle-repos-{uuid.uuid4().hex}",
                corpus_authority=None,
            )
            resources.callback(client.delete_collection, store.collection_name)
            store.ensure_collection()

        users = f"lifecycle-users-{uuid.uuid4().hex}"
        client.create_collection(users, vectors_config=models.VectorParams(
            size=REPOSITORY_EMBEDDING_DIM, distance=models.Distance.COSINE))
        resources.callback(client.delete_collection, users)
        pipeline = RepositoryEmbeddingPipeline(embedder=Encoder())
        retriever = QdrantV2Retriever(client=client, repository_collection=store.collection_name,
            user_collection=users, heavy_ranker_enabled=False)
        v2.repository_store = lambda: store
        v2.repository_embedding_pipeline = lambda: pipeline
        v2._repository_job_lock = lambda _: nullcontext(Lock())
        v2.retriever = lambda: retriever
        listener = resources.enter_context(socket.socket())
        listener.bind(('127.0.0.1', 0))
        listener.listen(128)
        print(f'CONTRACT_PORT={listener.getsockname()[1]}', flush=True)
        uvicorn.Server(uvicorn.Config(app, lifespan='off', log_level='error')).run(sockets=[listener])


def stop(_signal, _frame):
    # Uvicorn re-raises SIGTERM after shutdown. Unwind the owned collections.
    raise SystemExit(0)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, stop)
    serve()
