import os
import unittest
from pathlib import Path
from unittest.mock import patch
import settings

class SettingsTests(unittest.TestCase):
    def test_explicit_model_directory(self):
        with patch.dict(os.environ, {'TRANSCRIBER_WHISPER':str(Path.cwd()/'offline-model')}):
            self.assertEqual(settings.whisper_directory(Path.cwd()),Path.cwd()/'offline-model')

    def test_frozen_root_is_local_app_data(self):
        with patch.object(settings.sys,'frozen',True,create=True):
            self.assertEqual(settings.application_directory(), Path(os.environ['LOCALAPPDATA'])/'LocalTranscriber')
