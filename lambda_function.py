import json
import os
import boto3
from openai import OpenAI

# Environment variables:
# BEDROCK_REGION     -> e.g. "us-east-1"
# KNOWLEDGE_BASE_ID  -> your Bedrock Knowledge Base ID
# OPENAI_MODEL       -> e.g. "gpt-4o-mini"
BEDROCK_REGION = os.environ.get("BEDROCK_REGION", "us-east-1")
KNOWLEDGE_BASE_ID = os.environ["KNOWLEDGE_BASE_ID"]
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

# To fetch OpenAI API Key
ssm = boto3.client('ssm')

def get_ssm_value(name):
    # This function fetches the value from SSM Parameter Store
    parameter = ssm.get_parameter(Name=name, WithDecryption=True)
    return parameter['Parameter']['Value']

OPENAI_API_KEY = get_ssm_value('OPENAI_API_KEY') # Got API Key

bedrock_agent = boto3.client("bedrock-agent-runtime", region_name=BEDROCK_REGION)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

def lambda_handler(event, context):
    """Handle HTTP requests from the browser via Lambda Function URL."""
    try:
        # Detect HTTP method (works for Function URL & API Gateway-style events)
        method = (
            event.get("requestContext", {})
            .get("http", {})
            .get("method")
            or event.get("httpMethod")
        )

        # 1) CORS preflight
        if method == "OPTIONS":
            return _response(200, {"message": "CORS preflight OK"})

        # 2) Only allow POST for normal requests
        if method != "POST":
            return _response(405, {"error": f"Method {method} not allowed"})

        # Parse JSON body from the browser
        body = json.loads(event.get("body") or "{}")

        question = (body.get("question") or "").strip()
        user_context = (body.get("context") or "").strip()

        if not question:
            return _response(400, {"error": "Field 'question' is required."})

        # Optional extra hint for retrieval
        full_input = question
        if user_context:
            full_input = f"{question}\n\nAdditional context from user:\n{user_context}"

        # Call Bedrock Knowledge Base for retrieval only (no generation)
        resp = bedrock_agent.retrieve(
            knowledgeBaseId=KNOWLEDGE_BASE_ID,
            retrievalQuery={"text": full_input}
        )

        # Extract retrieved documents
        retrieved_docs = resp.get("retrievalResults", [])
        
        # Build context from retrieved documents
        context_text = ""
        citation_count = len(retrieved_docs)
        
        for idx, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", {}).get("text", "")
            if content:
                context_text += f"\n\n[Document {idx}]:\n{content}"

        # Generate answer using OpenAI with retrieved context
        if context_text:
            prompt = f"""Answer the following question based on the provided context. If the context doesn't contain enough information to answer the question, say so.

Context:{context_text}

Question: {question}

Answer:"""
        else:
            prompt = f"Question: {question}\n\nAnswer:"

        completion = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )

        answer_text = completion.choices[0].message.content.strip()

        if not answer_text:
            answer_text = "No answer generated."

        result = {
            "answer": answer_text,
            "citation_count": citation_count,
        }

        return _response(200, result)

    except Exception as e:
        print("Error:", e)
        return _response(500, {"error": f"Internal error: {str(e)}"})

def _response(status_code, body):
    """Build HTTP response with CORS headers."""
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "OPTIONS,POST",
        },
        "body": json.dumps(body),
    }