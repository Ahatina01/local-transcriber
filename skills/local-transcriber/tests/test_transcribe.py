import importlib.util
from pathlib import Path
import tempfile
import unittest

F = Path(__file__).resolve().parents[1] / 'scripts' / 'transcribe.py'
spec = importlib.util.spec_from_file_location('transcribe', F)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Tests(unittest.TestCase):
    def test_time(self):
        self.assertEqual(mod.stamp(3661.230), '01:01:01.230')
        self.assertEqual(mod.stamp(61.25, srt=True), '00:01:01,250')
    def test_file_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'test.mp4'
            p.write_bytes(b'a')
            mod.ensure_input(p)
            with self.assertRaises(ValueError):
                mod.ensure_input(Path(tmp) / 'missing.wav')
    def test_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'in.mp4'
            result = mod.save_results([{'start':0.2,'end':2.8,'text':'Привет'}], Path(tmp)/'out', src)
            self.assertIn('Привет', Path(result['transcript']).read_text(encoding='utf-8'))
            self.assertIn('00:00:00,200', Path(result['subtitles']).read_text(encoding='utf-8'))
    def test_upstream_output_no_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = mod.save_results([{'start':None,'end':None,'text':'Текст'}], Path(tmp)/'out', Path(tmp)/'a.wav')
            self.assertNotIn('subtitles', result)

if __name__ == '__main__': unittest.main()
