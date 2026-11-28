# Knobs to vary

Settings an experiment can change to see how they affect what the student learns.

## Knobs

- **The student says where reading stopped.** By default (`--stopped-reading`), the student quotes the stopping sentence and says the rest of the message went unread; `--no-stopped-reading` turns that off so the student says only where confusion happened, closer to how people type in chat.
- **The teacher knows the student stops at its first confusion.** The teacher's prompt says that the student stops reading at the first sentence it cannot follow, so anything after that sentence is lost.
- **The teacher model.** Compare Claude (`Opus`, `Sonnet`, `Haiku`), OpenAI (`Astra`, `Sol`), and Gemini (`Carbon`, `Neon`) while holding the tagger and student fixed.
- **The teacher's reasoning effort and prompting.** Vary how much the teacher thinks before writing, and prompt the teacher to check what the student has confirmed and define unconfirmed prerequisites from scratch: once in the system prompt (`--teacher-tom-prompt`), as a per-turn reminder (`--teacher-tom-reminder`), or via a persistent `<student_state>` scratchpad (`--teacher-scratchpad`).
- **The teacher sees the concepts.** The teacher's prompt lists the 61 curriculum concept names alphabetically, without definitions, prerequisite edges, or which ones the student knows (`--teacher-sees-concepts`).

## Controls

- **The teacher knows what the student knows.** Before each turn, a private note lists alphabetically both the concepts the student already knows and the concepts still needed (`--teacher-sees-known`). This bounds how well the teacher can sequence and write explanations when student-state uncertainty is removed.
