# Knobs to vary

Settings an experiment can change to see how they affect what the student learns.

## Knobs

- **The student says where reading stopped.** By default (`--stopped-reading`), the student quotes the stopping sentence and says the rest of the message went unread; `--no-stopped-reading` turns that off so the student says only where confusion happened, closer to how people type in chat.
- **The teacher knows the student stops at its first confusion.** The teacher's prompt says that the student stops reading at the first sentence it cannot follow, so anything after that sentence is lost.
- **The teacher model.** The teacher is Opus, Sonnet or Haiku.
- **The teacher's reasoning effort.** The teacher thinks more or less before it writes, or not at all.
- **The teacher asks first.** The teacher's prompt tells it to ask what the student knows before it teaches.
- **The teacher sees the concepts.** The teacher's prompt lists the names of the graph's concepts, without what each one is and without saying which ones the student knows. Turn it on with `--teacher-sees-concepts`.

## Controls

- **The teacher knows exactly what the student knows.** Before each turn, a private note lists both the concepts the student already knows and the concepts still needed (not yet known). Turn it on with `--teacher-sees-known`. This shows how far a teacher gets without having to work out what the student knows, which is the best result the teacher could reach.
