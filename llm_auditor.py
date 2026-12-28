
"""Augle AI - Agentic RAG Vehicle Dataset Auditor."""

import json
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

MODEL = "openai/gpt-oss-120b"

ANNOTATION_FILE = Path(
    "data/vehicle_dataset/annotations/vehicles_coco.json"
)

METRICS_FILE = Path("metrics.json")
EVALUATION_FILE = Path("evaluation_results.json")

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "augle_vehicle_dataset"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

client = None
embedder = None
collection = None


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

def initialize():

    global client, embedder, collection

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY missing. Check your .env file."
        )

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Vehicle annotation file not found: {ANNOTATION_FILE}"
        )

    client = Groq(api_key=api_key)

    print("Loading sentence embedding model...")

    embedder = SentenceTransformer(EMBEDDING_MODEL)

    db = chromadb.PersistentClient(path=CHROMA_PATH)

    collection = db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("Auditor initialization completed.")


# --------------------------------------------------
# LOAD COCO DATASET
# --------------------------------------------------

def load_coco():

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

    with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
        coco = json.load(file)

    return coco


# --------------------------------------------------
# DATASET STATISTICS
# --------------------------------------------------

def dataset_statistics(coco):

    categories = {
        category["id"]: category["name"]
        for category in coco["categories"]
    }

    counts = {
        name: 0 for name in categories.values()
    }

    images_with_annotations = set()

    for annotation in coco["annotations"]:

        category_name = categories.get(
            annotation["category_id"],
            "unknown"
        )

        counts[category_name] = (
            counts.get(category_name, 0) + 1
        )

        images_with_annotations.add(
            annotation["image_id"]
        )

    return {
        "images": len(coco["images"]),
        "annotated_images": len(images_with_annotations),
        "images_without_annotations": (
            len(coco["images"]) - len(images_with_annotations)
        ),
        "annotations": len(coco["annotations"]),
        "number_of_classes": len(categories),
        "class_counts": counts
    }


# --------------------------------------------------
# BOUNDING BOX AUDIT
# --------------------------------------------------

def find_small_boxes(coco, min_area=1000):

    flagged = []

    categories = {
        category["id"]: category["name"]
        for category in coco["categories"]
    }

    for annotation in coco["annotations"]:

        x, y, width, height = annotation["bbox"]

        area = width * height

        if area < min_area:

            flagged.append({
                "annotation_id": annotation["id"],
                "image_id": annotation["image_id"],
                "category": categories.get(
                    annotation["category_id"],
                    "unknown"
                ),
                "bbox": annotation["bbox"],
                "area": round(area, 2)
            })

    return {
        "threshold": min_area,
        "flagged_count": len(flagged),
        "flagged_annotations": flagged
    }


# --------------------------------------------------
# DATASET CLASS DISTRIBUTION
# --------------------------------------------------

def class_distribution(coco):

    statistics = dataset_statistics(coco)

    total = statistics["annotations"]

    distribution = {}

    for class_name, count in statistics["class_counts"].items():

        distribution[class_name] = {
            "count": count,
            "percentage": round(
                (count / total) * 100, 2
            ) if total else 0
        }

    return distribution


# --------------------------------------------------
# TRAINING AND EVALUATION RESULTS
# --------------------------------------------------

def load_training_metrics():

    if not METRICS_FILE.exists():
        return {"message": "Training metrics not found."}

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_evaluation_results():

    if not EVALUATION_FILE.exists():
        return {"message": "Evaluation results not found."}

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# CREATE RAG DOCUMENT CHUNKS
# --------------------------------------------------

def create_chunks(coco):

    chunks = []

    categories = {
        category["id"]: category["name"]
        for category in coco["categories"]
    }

    images = {
        image["id"]: image
        for image in coco["images"]
    }

    statistics = dataset_statistics(coco)

    chunks.append(
        "VEHICLE DATASET SUMMARY: "
        + json.dumps(statistics)
    )

    chunks.append(
        "VEHICLE CLASS DISTRIBUTION: "
        + json.dumps(class_distribution(coco))
    )

    # Individual annotation documents.
    for annotation in coco["annotations"]:

        image = images.get(
            annotation["image_id"],
            {}
        )

        class_name = categories.get(
            annotation["category_id"],
            "unknown"
        )

        x, y, width, height = annotation["bbox"]

        area = width * height

        chunks.append(
            f"Vehicle annotation. "
            f"Annotation ID: {annotation['id']}. "
            f"Image ID: {annotation['image_id']}. "
            f"Image filename: {image.get('file_name', 'unknown')}. "
            f"Vehicle class: {class_name}. "
            f"Bounding box: {[x, y, width, height]}. "
            f"Bounding box area: {round(area, 2)} pixels."
        )

    # Training history.
    metrics = load_training_metrics()

    if isinstance(metrics, list):

        for metric in metrics:

            chunks.append(
                "TRAINING EPOCH RESULTS: "
                + json.dumps(metric)
            )

    else:

        chunks.append(
            "TRAINING METRICS: "
            + json.dumps(metrics)
        )

    # Evaluation results.
    evaluation = load_evaluation_results()

    chunks.append(
        "MODEL EVALUATION RESULTS: "
        + json.dumps(evaluation)
    )

    return chunks


# --------------------------------------------------
# BUILD CHROMADB VECTOR STORE
# --------------------------------------------------

def build_vector_store():

    coco = load_coco()

    chunks = create_chunks(coco)

    if not chunks:
        raise ValueError("No documents available for indexing.")

    print("\nBuilding vehicle dataset vector store...")

    # Remove old documents from this collection.
    existing = collection.get()

    if existing["ids"]:

        collection.delete(
            ids=existing["ids"]
        )

    embeddings = embedder.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()

    ids = [
        f"vehicle_chunk_{index}"
        for index in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )

    print("\nVECTOR STORE READY")
    print("-" * 45)
    print("Indexed documents:", len(chunks))
    print("Collection:", COLLECTION_NAME)
    print("Stored documents:", collection.count())


# --------------------------------------------------
# SEMANTIC RETRIEVAL
# --------------------------------------------------

def retrieve_context(question, top_k=5):

    if collection.count() == 0:
        return []

    query_embedding = embedder.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    documents = results.get("documents", [[]])

    return documents[0] if documents else []


# --------------------------------------------------
# GROQ FUNCTION-CALLING TOOLS
# --------------------------------------------------

TOOLS = [

    {
        "type": "function",
        "function": {
            "name": "dataset_statistics",
            "description": (
                "Get vehicle dataset image counts, annotation "
                "counts and class distribution."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "find_small_boxes",
            "description": (
                "Find vehicle annotations with bounding box "
                "area below a specified threshold."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_area": {
                        "type": "number",
                        "description": (
                            "Minimum bounding box area in pixels squared."
                        )
                    }
                },
                "required": ["min_area"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "class_distribution",
            "description": (
                "Get the annotation count and percentage "
                "for each vehicle class."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_model_evaluation",
            "description": (
                "Get model accuracy, macro F1, confusion matrix "
                "and per-class evaluation metrics."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_training_history",
            "description": (
                "Get epoch-wise training loss, validation loss "
                "and accuracy."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


# --------------------------------------------------
# EXECUTE PYTHON TOOLS
# --------------------------------------------------

def execute_tool(name, arguments):

    coco = load_coco()

    if name == "dataset_statistics":

        return dataset_statistics(coco)

    if name == "find_small_boxes":

        return find_small_boxes(
            coco,
            float(arguments.get("min_area", 1000))
        )

    if name == "class_distribution":

        return class_distribution(coco)

    if name == "get_model_evaluation":

        return load_evaluation_results()

    if name == "get_training_history":

        return load_training_metrics()

    return {"error": f"Unknown tool: {name}"}


# --------------------------------------------------
# AGENTIC RAG AUDITOR
# --------------------------------------------------

def ask_auditor(question):

    context = retrieve_context(question)

    messages = [

        {
            "role": "system",
            "content": (
                "You are Augle AI, an intelligent vehicle dataset "
                "auditing assistant.\n\n"

                "Your responsibilities include:\n"
                "1. Analyze vehicle dataset quality.\n"
                "2. Explain class distribution and annotation counts.\n"
                "3. Identify suspicious bounding boxes.\n"
                "4. Explain model training and evaluation results.\n"
                "5. Answer questions using retrieved dataset context.\n\n"

                "Use Python tools whenever exact numerical "
                "statistics or evaluation values are required.\n\n"

                "Never invent dataset statistics, training metrics, "
                "or model performance.\n\n"

                "If information is unavailable, clearly say so.\n\n"

                "Distinguish between a vehicle crop classifier "
                "and a complete object detection model."
            )
        },

        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Retrieved vehicle dataset context:\n"
                + "\n".join(context)
            )
        }
    ]

    # Agentic tool-calling loop.
    for _ in range(5):

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or "No response generated."

        messages.append(
            message.model_dump(exclude_none=True)
        )

        for call in message.tool_calls:

            name = call.function.name

            arguments = json.loads(
                call.function.arguments or "{}"
            )

            print(
                f"\n[Python tool executed: {name}]"
            )

            result = execute_tool(
                name,
                arguments
            )

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result)
            })

    return "Maximum tool-call iterations reached."


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    try:

        initialize()

        build_vector_store()

        print("\n" + "=" * 55)
        print("AUGLE AI - AGENTIC RAG VEHICLE DATASET AUDITOR")
        print("=" * 55)

        print("Dataset: Vehicle COCO dataset")
        print("Embedding model:", EMBEDDING_MODEL)
        print("LLM:", MODEL)
        print("Vector database: ChromaDB")

        print("\nAsk questions about your dataset.")
        print("Type 'quit' to exit.\n")

        while True:

            question = input("You: ").strip()

            if question.lower() in ["quit", "exit"]:
                print("\nAuditor session ended.")
                break

            if not question:
                continue

            try:

                answer = ask_auditor(question)

                print("\nAugle AI:", answer, "\n")

            except Exception as error:

                print(
                    "\nAuditor error:",
                    str(error),
                    "\n"
                )

    except Exception as error:

        print("\nInitialization error:", str(error))
