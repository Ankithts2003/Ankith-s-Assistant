<!-- Replace this sample with your real projects. The loader ignores HTML comments. -->

# Projects

## Docs RAG

Docs RAG is a question-answering app over a documentation set. It splits markdown into chunks, embeds those chunks with a small local embedding model, stores the vectors in Chroma, and retrieves the top few chunks for each question. A hosted chat model then answers only from those chunks and the reply cites the source file.

Stack: Python, FastAPI, Chroma, and sentence embeddings. This is Ankith's strongest project because it covers chunking, retrieval, grounded answers, and citations end to end.

## Campus Events API

Campus Events API is a small service for listing campus events and signing up attendees. Organizers can create an event, and students can reserve a seat until capacity is full.

Stack: Python, FastAPI, PostgreSQL, and Docker. Signup is one transaction so two people cannot take the last seat at the same time.
