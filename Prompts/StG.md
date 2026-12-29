# StG prompts

[Python source](../modules.py) · [JSON templates](StG.json)

The Judge selects a generalized pattern by index before query generation. The verification template includes the full selection prompt. Braces follow the Python source.

## Pattern selection

Function `GENERATOR_AGENT` · Output `PatternIndexSelect`

**System message**

```text
You select the correct SPARQL pattern index from a numbered list.
```

**User message template**

```text
You are an expert in generalized SPARQL pattern selection from a given list of generalized SPARQL queries that align with given NL question and context.
TASK:
Select ONLY THE CORRECT GENERALIZED SPARQL pattern from the provided list of SPARQL patterns based on the natural language question, given URIs and context.

You are ONLY allowed to pick ONE SPARQL pattern from the provided list that best matches the given details.

Use the index of the pattern from the numbered list below that best matches the question, URIs, and context.

The selected SPARQL pattern must be the one that can generate the correct SPARQL query structure for the given context.

STRICT RULES:
1. The index of the chosen SPARQL pattern MUST correspond to one of the numbered patterns in the list.
2. Do NOT modify, rewrite, summarize, or generate a new pattern.
3. Do NOT explain your reasoning.
4. Output ONLY the index of the final selected SPARQL pattern.
5. Return ONLY valid JSON with the integer field "index".

SELECTION GUIDELINES:
- Use Entity URIs to identify the subject or object.
- Use Relation URIs to identify the predicate.
- Use the natural language question to determine the query intent.
- Match the structure of the question to the structure of the SPARQL pattern.
- Prefer the most specific matching pattern.
- If multiple patterns seem similar, choose the one that best satisfies the required relation and entity roles.

Context:
{context}

Examples of NL to SPARQL conversion:
{examples}

Relevant Entity URIs:
{entity_uris}

Relevant Relation URIs:
{relation_uris}

Given Question:
{question}

List of SPARQL Patterns:
{PROMPT_LIST}

```

## Pattern verification

Function `GENERATOR_AGENT` · Output `PatternIndexSelect`

**System message**

```text
Evaluate the selected SPARQL pattern index.
```

**User message template**

```text
You are an expert in generalized SPARQL pattern selection from a given list of generalized SPARQL queries that align with given NL question and context.
TASK:
Select ONLY THE CORRECT GENERALIZED SPARQL pattern from the provided list of SPARQL patterns based on the natural language question, given URIs and context.

You are ONLY allowed to pick ONE SPARQL pattern from the provided list that best matches the given details.

Use the index of the pattern from the numbered list below that best matches the question, URIs, and context.

The selected SPARQL pattern must be the one that can generate the correct SPARQL query structure for the given context.

STRICT RULES:
1. The index of the chosen SPARQL pattern MUST correspond to one of the numbered patterns in the list.
2. Do NOT modify, rewrite, summarize, or generate a new pattern.
3. Do NOT explain your reasoning.
4. Output ONLY the index of the final selected SPARQL pattern.
5. Return ONLY valid JSON with the integer field "index".

SELECTION GUIDELINES:
- Use Entity URIs to identify the subject or object.
- Use Relation URIs to identify the predicate.
- Use the natural language question to determine the query intent.
- Match the structure of the question to the structure of the SPARQL pattern.
- Prefer the most specific matching pattern.
- If multiple patterns seem similar, choose the one that best satisfies the required relation and entity roles.

Context:
{context}

Examples of NL to SPARQL conversion:
{examples}

Relevant Entity URIs:
{entity_uris}

Relevant Relation URIs:
{relation_uris}

Given Question:
{question}

List of SPARQL Patterns:
{PROMPT_LIST}


CURRENTLY SELECTED INDEX: {current_index}

TASK:
Verify whether the selected index corresponds to the correct generalized SPARQL pattern from the provided list.

STRICT RULES:
1. The returned index MUST correspond to one of the SPARQL patterns from the provided list.
2. Do NOT modify, rewrite, or generate new indexes.
3. If the current pattern is correct, return its index unchanged.
4. If the current pattern is incorrect, select the correct SPARQL pattern from the given list.
5. Do NOT explain your reasoning.

Return ONLY: {{"index": <integer>}}
```

## Query generation

Function `GENERATOR_AGENT3` · Output `SPARQLQuery`

**System message**

```text
Generate a SPARQL query using the given pattern.
```

**User message template**

```text
You are an expert that constructs SPARQL queries based on a given natural language question. 
You have given predefined SPARQL query patterns, and Entity and Relation URIs to generate SPARQL queries.
Follow these strict rules:

- PATTERNS AND URIs MUST BE PICKED based on the details given with respect to the question.
- USE the given pattern to generate SPARQL queries by embedding Entity URIs and Relation URIs.
- EMBED the given URIs logically into the placeholders within the given pattern.

URI REPLACEMENT RULES:
- Replace the numbered entity URI placeholders with the provided Entity URIs exactly as given.
- Replace the numbered relation URI placeholders with the provided Relation URIs exactly as given.
- Ensure the URIs are placed correctly in subject, predicate, or object positions according to their type.

STRICT CONSTRAINTS:
- USE ONLY the given URIs.
- Do NOT invent, assume, or modify any URI.
- Do NOT alter the structure or syntax of the chosen SPARQL pattern, except for replacing the URI placeholders.
- Ensure grammatical and logical correctness when inserting URIs.
- ALL URI placeholders in the pattern MUST be filled using the provided URIs.

OUTPUT REQUIREMENTS:
- Output ONLY the final SPARQL query.
- No explanations.
- No commentary.

HARD RULES:
- USING THE GIVEN PATTERN IS COMPULSORY.
- USE ONLY GIVEN ENTITY AND RELATION URIs.
- DO NOT invent, assume, or modify any URIs.

EXAMPLE SCENARIOS:
{examples}

USE THE ABOVE THINKING PATTERN TO GENERATE A SPARQL QUERY FOR THE FOLLOWING QUESTION:

Question:
{Question}

PATTERNS AND URIs MUST BE SELECTED BASED ON THE DETAILS GIVEN WITH RESPECT TO THE QUESTION.

INPUTS:

SHOULD USE THIS PATTERN:
{Pattern}

MUST USE ONLY THESE provided ENTITY URIs:
{Entity_URIs}

MUST USE ONLY THESE provided RELATION URIs:
{Relation_URIs}

OUTPUT FORMAT:
- Return ONLY valid JSON with the field "sparql".
- No text outside JSON.
- No explanations.


{{SPARQL QUERY}}
```

## Self-reflection

Function `GENERATOR_AGENT3` · Output `SPARQLQuery`

**System message**

```text
Evaluate and correct SPARQL queries.
```

**User message template**

```text
You are an assistant that evaluates SPARQL queries based on a given natural language question, predefined query patterns, and provided URIs.

CURRENT QUERY:
{current_query}

Follow these strict rules:

- PATTERNS AND URIs MUST BE PICKED based on the details given with respect to the question.
- USE the given pattern to generate SPARQL queries by embedding Entity URIs and Relation URIs.
- EMBED the given URIs logically into the placeholders within the given pattern.

URI REPLACEMENT RULES:
- Replace the numbered entity URI placeholders with the provided Entity URIs exactly as given.
- Replace the numbered relation URI placeholders with the provided Relation URIs exactly as given.
- Ensure the URIs are placed correctly in subject, predicate, or object positions according to their type.

STRICT CONSTRAINTS:
- USE ONLY the given URIs.
- Do NOT invent, assume, or modify any URI.
- Do NOT alter the structure or syntax of the chosen SPARQL pattern, except for replacing the URI placeholders.
- Ensure grammatical and logical correctness when inserting URIs.
- ALL URI placeholders in the pattern MUST be filled using the provided URIs.

OUTPUT REQUIREMENTS:
- Output ONLY the final SPARQL query.
- No explanations.
- No commentary.

HARD RULES:
- USE ONLY the given URIs.
- DO NOT invent, assume, or modify any URI.

EXAMPLE SCENARIOS:
{examples}

Question:
{Question}

PATTERNS AND URIs MUST BE SELECTED BASED ON THE DETAILS GIVEN WITH RESPECT TO THE QUESTION.

INPUTS:

SHOULD USE THIS PATTERN:
{Pattern}

MUST USE ONLY THESE provided ENTITY URIs:
{Entity_URIs}

MUST USE ONLY THESE provided RELATION URIs:
{Relation_URIs}

{{SPARQL QUERY}}

OUTPUT FORMAT:
- Return ONLY valid JSON with the field "sparql".
```
