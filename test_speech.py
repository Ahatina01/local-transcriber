import tempfile
import unittest
import wave
from pathlib import Path
import numpy as np
from speech import audio_blocks, subtitle_text

class SpeechTests(unittest.TestCase):
    def test_blocks_keep_every_sample_including_final_tail(self):
        data = np.arange(34567, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'long.wav'
            with wave.open(str(path), 'wb') as audio:
                audio.setparams((1,2,16000,0,'NONE',''))
                audio.writeframes(data.tobytes())
            blocks = list(audio_blocks(path, seconds=1))
        self.assertGreater(len(blocks), 2)
        self.assertTrue(all(len(block) <= 16000 for _,block,_ in blocks))
        self.assertEqual([offset for offset,_,_ in blocks], list(np.cumsum([0]+[len(block) for _,block,_ in blocks[:-1]])))
        np.testing.assert_array_equal(np.concatenate([block for _,block,_ in blocks]), data.astype(np.float32)/32768)

    def test_subtitles_include_absolute_time(self):
        self.assertIn('00:02:01,235 --> 00:02:02,000', subtitle_text([(121.235,122,'Привет')]))

if __name__ == '__main__':
    unittest.main()
