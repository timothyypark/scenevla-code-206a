# Agent guidelines — isaac_drone_racer_private

## Code generation principle

The basic principle for code generation is to MINIMIZE the total cognitive load
of reading and editing code. In practice:

1. Code should be simple, easy to read, and not repeated across the codebase.
   When coding, look hard for abstractions that encapsulate multiple similar
   code blocks.
2. Minimize the number of unnecessary abstractions.
3. Code should be as efficient as possible given these constraints.
4. Functions should be as pure as possible.
5. Minimize the number of code paths in each function or computation. In
   practice: do not have arguments that can be `None` (or multiple types),
   which force special-casing.
6. Avoid overly defensive programming and do not raise exceptions. Errors are
   usually easy to trace when they happen. If you must ensure a precondition,
   strongly prefer `assert`.
7. Minimize the number of private classes/methods/functions/attributes/
   constants — ideally to zero.
8. There is always one version of the code. Do NOT worry about backward
   compatibility or deprecation, ever. When editing, imagine: "what would this
   code look like if I had designed it with this in mind from the start" — then
   go do that.
