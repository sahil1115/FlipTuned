// Extra test questions typed on the Evaluation screen: one per block, blocks separated by a line
// holding only "---" (so a question may contain blank lines and code).

export const MAX_EXTRA_QUESTIONS = 500; // EvaluateConfig.extra_questions
export const MAX_EXTRA_QUESTION_CHARS = 8000;

export function splitQuestions(text: string): string[] {
  return `\n${text}`
    .split(/\r?\n[ \t]*---[ \t]*(?=\r?\n|$)/)
    .map((q) => q.trim())
    .filter((q) => q.length > 0);
}

export function extraQuestionsError(questions: string[]): string | null {
  if (questions.length > MAX_EXTRA_QUESTIONS)
    return `At most ${MAX_EXTRA_QUESTIONS} questions.`;
  const long = questions.findIndex((q) => q.length > MAX_EXTRA_QUESTION_CHARS);
  if (long >= 0)
    return `Question ${long + 1} is longer than ${MAX_EXTRA_QUESTION_CHARS} characters.`;
  return null;
}
