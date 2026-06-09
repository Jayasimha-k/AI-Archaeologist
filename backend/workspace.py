import os
import json
import time
import uuid
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

NOTES_DB = os.path.join("data", "workspace_notes.json")

class ResearchWorkspace:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        os.makedirs("exports", exist_ok=True)
        self._load_notes()

    def _load_notes(self):
        if os.path.exists(NOTES_DB):
            try:
                with open(NOTES_DB, "r", encoding="utf-8") as f:
                    self.notes = json.load(f)
            except Exception as e:
                print(f"Error loading notes: {e}")
                self.notes = {}
        else:
            self.notes = {}
            self._save_notes_to_disk()

    def _save_notes_to_disk(self):
        try:
            with open(NOTES_DB, "w", encoding="utf-8") as f:
                json.dump(self.notes, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"Error writing notes: {e}")

    def save_note(self, note_id: str, title: str, content: str, tags: list = None) -> dict:
        if not title:
            title = "Untitled Research Note"
        if tags is None:
            tags = []

        now = time.strftime("%Y-%m-%d %H:%M:%S")

        if not note_id or note_id == "new":
            note_id = str(uuid.uuid4())
            self.notes[note_id] = {
                "id": note_id,
                "title": title,
                "content": content,
                "tags": tags,
                "created_at": now,
                "updated_at": now
            }
        else:
            if note_id in self.notes:
                self.notes[note_id]["title"] = title
                self.notes[note_id]["content"] = content
                self.notes[note_id]["tags"] = tags
                self.notes[note_id]["updated_at"] = now
            else:
                self.notes[note_id] = {
                    "id": note_id,
                    "title": title,
                    "content": content,
                    "tags": tags,
                    "created_at": now,
                    "updated_at": now
                }
        
        self._save_notes_to_disk()
        return self.notes[note_id]

    def list_notes(self) -> list:
        # Return notes sorted by updated time
        return sorted(list(self.notes.values()), key=lambda x: x["updated_at"], reverse=True)

    def delete_note(self, note_id: str) -> bool:
        if note_id in self.notes:
            del self.notes[note_id]
            self._save_notes_to_disk()
            return True
        return False

    def get_note(self, note_id: str) -> dict:
        return self.notes.get(note_id)

    def export(self, note_id: str, format_type: str) -> str:
        """
        Exports a note to markdown, json, or pdf and returns the file path.
        """
        note = self.get_note(note_id)
        if not note:
            return ""

        safe_title = "".join(c for c in note["title"] if c.isalnum() or c in (" ", "_", "-")).rstrip()
        safe_title = safe_title.replace(" ", "_")
        filename = f"{note_id}_{safe_title}"

        if format_type == "markdown":
            filepath = os.path.join("exports", f"{filename}.md")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"# {note['title']}\n\n")
                f.write(f"**Created:** {note['created_at']} | **Last Updated:** {note['updated_at']}\n")
                f.write(f"**Tags:** {', '.join(note['tags'])}\n\n")
                f.write("---\n\n")
                f.write(note["content"])
            return filepath

        elif format_type == "json":
            filepath = os.path.join("exports", f"{filename}.json")
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(note, f, indent=4, ensure_ascii=False)
            return filepath

        elif format_type == "pdf":
            filepath = os.path.join("exports", f"{filename}.pdf")
            try:
                c = canvas.Canvas(filepath, pagesize=letter)
                width, height = letter
                
                # Title
                c.setFont("Helvetica-Bold", 16)
                c.drawString(54, height - 54, note["title"])
                
                # Metadata
                c.setFont("Helvetica-Oblique", 9)
                c.drawString(54, height - 74, f"Created: {note['created_at']} | Updated: {note['updated_at']}")
                c.drawString(54, height - 88, f"Tags: {', '.join(note['tags'])}")
                
                # Separator
                c.setStrokeColorRGB(0.8, 0.7, 0.2)
                c.line(54, height - 100, width - 54, height - 100)
                
                # Content
                c.setFont("Helvetica", 10)
                text_y = height - 120
                lines = note["content"].split("\n")
                
                for line in lines:
                    if text_y < 54:  # New page check
                        c.showPage()
                        c.setFont("Helvetica", 10)
                        text_y = height - 54
                    
                    # Simple text wrapping to fit page width
                    words = line.split(" ")
                    current_line = []
                    for word in words:
                        current_line.append(word)
                        test_str = " ".join(current_line)
                        if c.stringWidth(test_str, "Helvetica", 10) > (width - 108):
                            # Pop the last word and print
                            current_line.pop()
                            c.drawString(54, text_y, " ".join(current_line))
                            text_y -= 14
                            current_line = [word]
                            if text_y < 54:
                                c.showPage()
                                c.setFont("Helvetica", 10)
                                text_y = height - 54
                    c.drawString(54, text_y, " ".join(current_line))
                    text_y -= 18
                
                c.save()
                return filepath
            except Exception as e:
                print(f"Error generating PDF: {e}")
                return ""

        return ""
