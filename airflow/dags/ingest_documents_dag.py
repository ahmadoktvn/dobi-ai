from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator


def run_ingest():
    import os
    from app.ingest import ingest_documents
    from app.vector_store import VectorStore

    opensearch_url = os.getenv("OPENSEARCH_BASE_URL", "http://opensearch:9200")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
    index_name = os.getenv("KB_DOCS_INDEX", "kb-documents")

    vector_store = VectorStore(base_url=opensearch_url, index_name=index_name)
    count = ingest_documents(
        knowledge_base_path="/opt/airflow/knowledge-base",
        vector_store=vector_store,
        index_name=index_name,
        ollama_base_url=ollama_url,
    )
    print(f"Ingest selesai: {count} chunk ter-index ke '{index_name}'.")


with DAG(
    dag_id="ingest_documents",
    description="Scan knowledge-base, chunk, embed, dan index ke OpenSearch",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["raresep", "dobi-ai", "rag"],
) as dag:
    ingest_task = PythonOperator(
        task_id="ingest_documents",
        python_callable=run_ingest,
    )
