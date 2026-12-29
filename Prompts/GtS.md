# GtS prompts

[Python source](../modules_GtS.py) · [JSON templates](GtS.json)

GtS generates and refines a query for each pattern. The Judge then selects a complete query. The verification template includes the full selection prompt. Braces follow the Python source.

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

ENTITY URIs:
{Entity_URIs}

RELATION URIs:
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

PREVIOUS ATTEMPTS HISTORY:
{attempt_history}

CURRENT ITERATION: {iteration} of {max_iterations}

Use the attempt history to avoid repeating the same mistakes. If you have seen this query before or a similar one that did not satisfy the pattern, try a different approach.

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

ENTITY URIs:
{Entity_URIs}

RELATION URIs:
{Relation_URIs}

OUTPUT FORMAT:
- Return ONLY valid JSON with the field "sparql".
```

## Candidate selection

Function `GENERATOR_AGENT` · Output `SPARQLQuerySelect`

**System message**

```text
You are an expert at picking the SPARQL query from the given list that best aligns with the natural language question.
```

**User message template**

```text
You are an expert at selecting the correct SPARQL query from a provided list of SPARQL query candidates based on a natural language question and given URIs. Follow all rules exactly.

TASK:
Select ONLY THE CORRECT SPARQL query from the provided list.

You MUST reason internally and pick the SPARQL query that is most aligned with the natural language question from the given list. Do NOT generate new queries.

You are ONLY allowed to pick ONE SPARQL query from the provided list of SPARQL queries that best matches the given details.

PICK the BEST SPARQL query that matches the given details from the "List of SPARQL queries given".

<Think and Follow>

STRICT RULES:
1. The chosen SPARQL query must be exactly one of the SPARQL queries from the provided list.
2. Do NOT modify, rewrite, or edit the selected SPARQL query.
3. Do NOT generate new URIs.
4. Do NOT output explanations or reasoning steps.
5. Output ONLY the final selected SPARQL query.

SELECTION GUIDELINES:
1. Match the meaning of the question with the generated list of SPARQL queries.
2. Match the entity type (country, cave, place, language, mountain, etc.).
3. Match numeric constraints (e.g., “more than two”, “more than 10”).
4. Match relation types (location, places, official language, etc.).

Use ONLY the given URIs:
- The selected query must be compatible with the Entity URI tags and Relation URI tags.
- Never introduce a URI not found in the given context.

Match the Examples Context:
- Use correct ontology classes (dbo:Cave, dbo:Country, etc.).
- Use correct relations (dbo:location, dbo:country, etc.).
- Ensure counting patterns follow GROUP BY and HAVING if required.

OUTPUT FORMAT:
- Output ONLY the chosen SPARQL query.
- No explanations, commentary, or reasoning.

FORBIDDEN:
- Inventing URIs
- Editing or rewriting SPARQL queries
- Combining multiple SPARQL queries
- Returning more than one query
- Generating new URIs
- Generating new triple patterns
- Adding comments or explanations

FINAL OUTPUT:
Return exactly ONE SPARQL query from the list of SPARQL queries that best aligns with the given question.

Context:
{context}

Examples:
{examples}

Entity URIs:
{entity_uris}

Relation URIs:
{relation_uris}

List of SPARQL queries given:
{SPARQL_LIST}

Given Question:
{question}

Output ONLY the final SPARQL query.

Return ONLY valid JSON with the field "sparql".

Rules for output:
- No explanations.
- No text outside JSON.
- No additional fields.


</Think and Follow>

OUTPUT SPARQL QUERY PICKED FROM List of SPARQL queries given:
{{SPARQL QUERY PICKED FROM THE GIVEN LIST}}
```

## Candidate verification

Function `GENERATOR_AGENT` · Output `SPARQLQuerySelect`

**System message**

```text
Evaluate the selected SPARQL query.
```

**User message template**

```text
You are an expert at selecting the correct SPARQL query from a provided list of SPARQL query candidates based on a natural language question and given URIs. Follow all rules exactly.

TASK:
Select ONLY THE CORRECT SPARQL query from the provided list.

You MUST reason internally and pick the SPARQL query that is most aligned with the natural language question from the given list. Do NOT generate new queries.

You are ONLY allowed to pick ONE SPARQL query from the provided list of SPARQL queries that best matches the given details.

PICK the BEST SPARQL query that matches the given details from the "List of SPARQL queries given".

<Think and Follow>

STRICT RULES:
1. The chosen SPARQL query must be exactly one of the SPARQL queries from the provided list.
2. Do NOT modify, rewrite, or edit the selected SPARQL query.
3. Do NOT generate new URIs.
4. Do NOT output explanations or reasoning steps.
5. Output ONLY the final selected SPARQL query.

SELECTION GUIDELINES:
1. Match the meaning of the question with the generated list of SPARQL queries.
2. Match the entity type (country, cave, place, language, mountain, etc.).
3. Match numeric constraints (e.g., “more than two”, “more than 10”).
4. Match relation types (location, places, official language, etc.).

Use ONLY the given URIs:
- The selected query must be compatible with the Entity URI tags and Relation URI tags.
- Never introduce a URI not found in the given context.

Match the Examples Context:
- Use correct ontology classes (dbo:Cave, dbo:Country, etc.).
- Use correct relations (dbo:location, dbo:country, etc.).
- Ensure counting patterns follow GROUP BY and HAVING if required.

OUTPUT FORMAT:
- Output ONLY the chosen SPARQL query.
- No explanations, commentary, or reasoning.

FORBIDDEN:
- Inventing URIs
- Editing or rewriting SPARQL queries
- Combining multiple SPARQL queries
- Returning more than one query
- Generating new URIs
- Generating new triple patterns
- Adding comments or explanations

FINAL OUTPUT:
Return exactly ONE SPARQL query from the list of SPARQL queries that best aligns with the given question.

Context:
{context}

Examples:
{examples}

Entity URIs:
{entity_uris}

Relation URIs:
{relation_uris}

List of SPARQL queries given:
{SPARQL_LIST}

Given Question:
{question}

Output ONLY the final SPARQL query.

Return ONLY valid JSON with the field "sparql".

Rules for output:
- No explanations.
- No text outside JSON.
- No additional fields.


</Think and Follow>

OUTPUT SPARQL QUERY PICKED FROM List of SPARQL queries given:
{{SPARQL QUERY PICKED FROM THE GIVEN LIST}}


CURRENT QUERY SELECTED:
{current_query}

Verify if this query is the correct one from the list.
If it is correct return it unchanged.
If it is incorrect select the correct query from the given list.
```
