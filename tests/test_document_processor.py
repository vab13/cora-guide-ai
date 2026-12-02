import unittest
from app.document_processor import process_document

class TestDocumentProcessor(unittest.TestCase):
    def test_unsupported_file(self):

        with self.assertRaises(ValueError):
            process_document("sample.txt")

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            process_document("missing.pdf")

if __name__ == "__main__":
    unittest.main()