# Guidance to run the CORD-19 RAG application

## Prerequisites

- The complete project folder, including both Compose files in `advanced_rag`.
- Docker Engine or Docker Desktop with Docker Compose v2 installed and running, and permission to run Docker commands.
- An NVIDIA GPU with compatible drivers and Docker GPU access configured. For native Linux Docker Engine, install and configure the NVIDIA Container Toolkit. Both the Ollama and notebook containers require NVIDIA GPU access in the supplied configuration.
- Internet access to download Docker images, the dataset and AI models.
- Sufficient free disk space, system RAM and GPU memory for the dataset, models and Elasticsearch. The development machine used approximately 12 GB of system RAM and an NVIDIA TITAN RTX with 24 GB of GPU memory; these are reference specifications, not verified minimum requirements.
- A web browser.

Python and its dependencies are installed inside Docker. No separate host Python installation or external API key is required for these steps.


## Run instructions

Run these commands in order, waiting for each to finish before proceeding. The application command stays running while the application is in use.

1. Open a terminal in the project root and enter the `advanced_rag` folder:

   ```bash
   cd advanced_rag
   ```

   Run all remaining commands from this folder so Docker Compose loads both supplied Compose files.

2. Build and start the containers:

   ```bash
   docker compose up -d --build --wait
   ```

3. Download the language model:

   ```bash
   docker compose exec ollama ollama pull qwen3:8b-q4_K_M
   ```

4. Prepare the dataset and create the Elasticsearch search index:

   ```bash
   docker compose exec notebook python /workspace/advanced_rag/run_setup.py --index cord19_round2_fresh_v1
   ```

   The first run downloads and processes the dataset and builds the index, which may take considerable time.

5. Run the retrieval evaluation for queries 1–35:

   ```bash
   docker compose exec -e INDEX=cord19_round2_fresh_v1 notebook python /workspace/advanced_rag/run_eval.py --first-id 1 --last-id 35
   ```

   Results are saved in `advanced_rag/data/evaluation` on the host. This evaluates retrieval, not generated answers.

6. Start the application using the same index:

   ```bash
   docker compose exec -e INDEX=cord19_round2_fresh_v1 notebook python /workspace/advanced_rag/app.py
   ```

   Keep this terminal running while using the application. The `INDEX` setting is required because the application's default index name differs from the one created in step 4.

7. Open **http://localhost:7860** in a browser and enter a question about COVID-19 literature.

8. When finished, press **Ctrl+C** in the application terminal, then stop the containers:

   ```bash
   docker compose down
   ```

   Downloaded models, the index and chat history are retained in Docker volumes. Generated dataset and evaluation files remain in the project folder. To use the prepared application again, repeat steps 2, 6 and 7. Avoid `docker compose down -v` if you want to retain the Docker volumes.
