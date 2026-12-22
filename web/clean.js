// The text as the model is to see it. The twin of clean_text() in marker/model.py: change both together.

/** Non-breaking spaces become plain spaces, and every kind of line end becomes "\n". */
export function cleanText(text) {
  return text.replace(/[\u00a0\u2007\u202f]/g, " ").replace(/\r\n?/g, "\n");
}
