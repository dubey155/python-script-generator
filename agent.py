
import ast
import json
import os
import re
import subprocess
import sys
import tempfile

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from your .env file.")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=API_KEY)

MAX_ATTEMPTS = 3
EXECUTION_TIMEOUT = 10


# --------------------------------------------------
# 2. CUSTOM ERROR
# --------------------------------------------------

class AgentError(Exception):
    """Error raised when the agent cannot process a task."""
    pass


# --------------------------------------------------
# 3. CALL GEMINI
# --------------------------------------------------

def ask_gemini(prompt, temperature=0.2):

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature
        )
    )

    if not response.text:
        raise AgentError("Gemini returned an empty response.")

    return response.text.strip()


# --------------------------------------------------
# 4. CLASSIFY THE USER'S TASK
# --------------------------------------------------

def classify_task(task):

    prompt = f"""
You are a strict task classifier for a Python programming agent.

Your job is to decide whether the user's request is suitable
for solving through a Python program.

ACCEPT these types of tasks:

1. Programming and coding problems.
2. Mathematical calculations and numerical problems.
3. Algorithm and data structure problems.
4. Logical reasoning problems that can be solved computationally.
5. Puzzles that can reasonably be solved using Python.
6. Data processing, automation, and file-processing tasks.
7. Simulations and computational experiments.
8. Scientific calculations that can be implemented in Python.

REJECT these types of tasks:

1. General knowledge questions.
2. Questions asking for facts, definitions, or descriptions.
3. Questions about people, places, history, or current events.
4. Opinions, jokes, stories, or casual conversation.
5. Medical, legal, or general advice.
6. Requests for programs in languages other than Python.
7. Requests that do not have a meaningful computational solution.
8. Requests that merely mention Python but do not ask for a
   computational task.

IMPORTANT EXAMPLES:

"What is the colour of the Sun?" -> REJECT
"Who is the Prime Minister of India?" -> REJECT
"Tell me a joke" -> REJECT
"Write a Java program" -> REJECT
"Create a Python calculator" -> ACCEPT
"Calculate factorial of 10" -> ACCEPT
"Solve this quadratic equation" -> ACCEPT
"Find the shortest path in a graph" -> ACCEPT
"Check whether a number is prime" -> ACCEPT
"Solve this logical puzzle using Python" -> ACCEPT

If a request is ambiguous, reject it.

Return ONLY valid JSON in this exact format:

{{
    "supported": true,
    "category": "mathematics",
    "reason": "This is a mathematical calculation."
}}

For rejected requests:

{{
    "supported": false,
    "category": "general knowledge",
    "reason": "This is a general knowledge question, not a programming task."
}}

USER REQUEST:
{task}
"""

    response = ask_gemini(prompt, temperature=0)

    # Remove possible Markdown JSON fences
    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response.strip(),
        flags=re.IGNORECASE
    )

    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        raise AgentError("Task classification failed. Please try again.")

    if not isinstance(result, dict):
        raise AgentError("Invalid classification response.")

    if not isinstance(result.get("supported"), bool):
        raise AgentError("Invalid classification result.")

    return result


# --------------------------------------------------
# 5. REMOVE MARKDOWN CODE FENCES
# --------------------------------------------------

def clean_code(code):

    code = code.strip()

    code = re.sub(
        r"^```(?:python|py)?\s*",
        "",
        code,
        flags=re.IGNORECASE
    )

    code = re.sub(r"\s*```$", "", code)

    return code.strip()


# --------------------------------------------------
# 6. VALIDATE PYTHON CODE
# --------------------------------------------------

def validate_python_only(code):

    if not code or not code.strip():
        return False, "Generated code is empty."

    # Reject common signatures of other languages.
    non_python_patterns = [
        r"#include\s*[<\"]",
        r"\busing\s+namespace\s+std",
        r"\bint\s+main\s*\(",
        r"\bpublic\s+static\s+void\s+main",
        r"\bSystem\.out\.println",
        r"\bconsole\.log\s*\(",
        r"<\?php",
        r"<!DOCTYPE\s+html",
        r"\bSELECT\s+.+\s+FROM\b",
    ]

    for pattern in non_python_patterns:
        if re.search(pattern, code, re.IGNORECASE):
            return False, "Generated code appears to use another language."

    # Check Python syntax using AST.
    try:
        ast.parse(code)
    except SyntaxError as error:
        return False, f"Python syntax error: {error}"

    return True, "Valid Python syntax."


# --------------------------------------------------
# 7. EXECUTE PYTHON CODE
# --------------------------------------------------

def validate_and_run_python(code):

    valid, message = validate_python_only(code)

    if not valid:
        return {
            "valid": False,
            "success": False,
            "output": "",
            "error": message
        }

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            script_path = Path(temp_dir) / "generated_script.py"

            script_path.write_text(
                code,
                encoding="utf-8"
            )

            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(script_path)
                ],
                capture_output=True,
                text=True,
                timeout=EXECUTION_TIMEOUT,
                cwd=temp_dir,
                stdin=subprocess.DEVNULL
            )

            return {
                "valid": True,
                "success": result.returncode == 0,
                "exit_code": result.returncode,
                "output": result.stdout.strip(),
                "error": result.stderr.strip()
            }

    except subprocess.TimeoutExpired:
        return {
            "valid": True,
            "success": False,
            "output": "",
            "error": "Execution timed out after 10 seconds."
        }

    except Exception as error:
        return {
            "valid": True,
            "success": False,
            "output": "",
            "error": str(error)
        }


# --------------------------------------------------
# 8. GENERATE PYTHON CODE
# --------------------------------------------------

def generate_python_code(task, previous_error=None):

    error_instruction = ""

    if previous_error:
        error_instruction = f"""
The previous generated code failed.

ERROR:
{previous_error}

Fix the error and generate a corrected complete program.
"""

    prompt = f"""
You are an expert Python programmer.

Generate a complete Python program to solve the user's task.

STRICT RULES:

1. Generate Python code only.
2. Do not generate C, C++, Java, JavaScript, or any other language.
3. Solve the actual task, not an unrelated task.
4. Use Python standard libraries whenever possible.
5. Write readable and understandable code.
6. Include necessary imports.
7. The program must be executable.
8. Print the final answer or a meaningful result.
9. Include a small example or test when appropriate.
10. Do not include explanations outside the code.
11. Do not generate placeholder code.
12. Do not invent an answer to an unrelated factual question.

{error_instruction}

USER TASK:
{task}

Return ONLY the complete Python code.
"""

    return clean_code(ask_gemini(prompt, temperature=0.2))


# --------------------------------------------------
# 9. MAIN AGENT
# --------------------------------------------------

def run_agent(task):

    if not isinstance(task, str) or not task.strip():
        return "### Error\nPlease enter a valid task."

    task = task.strip()

    if len(task) > 5000:
        return "### Error\nTask is too long. Maximum 5000 characters."

    try:

        # STEP 1: Classify the request.
        classification = classify_task(task)

        if not classification["supported"]:

            reason = classification.get(
                "reason",
                "This request is not suitable for a Python programming task."
            )

            return (
                "### Error\n"
                "Your request was rejected.\n\n"
                f"**Reason:** {reason}\n\n"
                "This agent only accepts coding, mathematical, "
                "logical, algorithmic, and computational tasks "
                "that can reasonably be solved using Python."
            )

        # STEP 2: Generate and validate code.
        previous_error = None

        for attempt in range(1, MAX_ATTEMPTS + 1):

            code = generate_python_code(
                task,
                previous_error
            )

            valid, validation_message = validate_python_only(code)

            if not valid:
                previous_error = validation_message
                continue

            # STEP 3: Execute the generated Python program.
            execution = validate_and_run_python(code)

            if not execution["valid"]:
                previous_error = execution["error"]
                continue

            if not execution["success"]:
                previous_error = execution["error"]
                continue

            if not execution["output"]:
                previous_error = (
                    "The program ran successfully but produced no output. "
                    "Print the result or a meaningful confirmation."
                )
                continue

            # STEP 4: Return successful result.
            return f"""### Python Script

```python
{code}
```

### Output

```text
{execution["output"]}
```
"""

        return (
            "### Error\n"
            "Unable to generate a valid Python program after "
            f"{MAX_ATTEMPTS} attempts.\n\n"
            f"**Last error:** {previous_error}"
        )

    except AgentError as error:
        return f"### Error\n{error}"

    except Exception as error:
        return (
            "### Error\n"
            "An unexpected error occurred while processing your task.\n\n"
            f"**Details:** {error}"
        )


# --------------------------------------------------
# 10. LOCAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    print("Python Script Generator Agent")
    print("Type 'exit' to quit.")

    while True:

        user_task = input("\nEnter your task: ").strip()

        if user_task.lower() == "exit":
            break

        result = run_agent(user_task)

        print("\n" + result)
