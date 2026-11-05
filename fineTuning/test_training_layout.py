"""Regression checks for shared preparation and relocated training entrypoints."""
import contextlib
import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from fineTuning import common
from fineTuning import fineTune_yolo26_visDrone as standard
from fineTuning import fineTune_yolo26_s21222 as modified
from fineTuning import download_list_yoloModels as downloads
from fineTuning.create_yolo26_p2 import create_p2_model


class TrainingLayoutTests(unittest.TestCase):
    def test_trainers_share_preparation_options_and_evaluation(self):
        for name in ('build_train_arguments', 'load_config', 'prepare_sahi_dataset', 'test'):
            self.assertIs(getattr(standard, name), getattr(modified, name))
        self.assertTrue(common.DEFAULT_CONFIG.is_file())
        options = common.build_train_arguments(dict(input_height=64, input_width=128, epochs=2, batch=1))
        self.assertEqual(options['imgsz'], 128)
        self.assertTrue(options['rect'])
        self.assertEqual(options['mosaic'], 0.)
        self.assertEqual(options['epochs'], 2)

    def test_shared_evaluation_passes_root_without_duplicate_model_directory(self):
        config = dict(test_images='images', test_annotations='annotations', evaluation_dir='results',
                      input_height=64, input_width=128, test_conf=.02)
        with patch('eval.eval_yolo26_visDrone.run_model', return_value={'done': True}) as run:
            self.assertEqual(standard.test('weights/best.pt', config), {'done': True})
        self.assertEqual(run.call_args.kwargs['output_dir'], 'results')
        self.assertEqual(run.call_args.kwargs['crop_size'], (64, 128))
        self.assertEqual(run.call_args.kwargs['prediction_conf'], .02)

    def test_preparation_preserves_crop_policy_labels_and_metadata(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            for split in ('train', 'val'):
                source = root / 'source' / split
                (source / 'images').mkdir(parents=True)
                (source / 'annotations').mkdir()
                cv2.imwrite(str(source / 'images/im.jpg'), np.zeros((64, 160, 3), np.uint8))
                # Only the first object lies strictly inside the full 128-wide tile.
                (source / 'annotations/im.txt').write_text(
                    '10,10,10,10,1,4,0,0\n0,10,10,10,1,1,0,0\n140,10,10,10,1,1,0,0\n')
            config = dict(root=str(root / 'source'), prepared_dataset=str(root / 'prepared'),
                          input_height=64, input_width=128, overlap=.2)
            data_yaml = common.prepare_sahi_dataset(config)
            standard.validate_prepared_dataset(data_yaml, config)
            data = yaml.safe_load(data_yaml.read_text())
            self.assertEqual(list(data['names'].values()), common.CLASS_NAMES)
            for split in ('train', 'val'):
                tiles = list((data_yaml.parent / 'images' / split).glob('*.jpg'))
                labels = list((data_yaml.parent / 'labels' / split).glob('*.txt'))
                self.assertEqual(len(tiles), 1)
                self.assertEqual(cv2.imread(str(tiles[0])).shape[:2], (64, 128))
                self.assertEqual(labels[0].read_text().split()[0], '3')
                self.assertEqual(len(labels[0].read_text().splitlines()), 1)

    def test_sibling_p2_weights_are_preferred_and_explicit_weights_win(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'weights_p2').mkdir()
            (root / 'weights').mkdir()
            p2 = root / 'weights_p2/yolo26n-p2.pt'
            base = root / 'weights/yolo26n.pt'
            p2.touch()
            base.touch()
            with patch.object(modified, 'PROJECT_ROOT', root / 'source'):
                self.assertEqual(modified.resolve_weights(), p2)
                self.assertEqual(modified.resolve_weights(base), base)
                p2.unlink()
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(modified.resolve_weights(), base)

    def test_downloader_import_is_inert_and_download_targets_are_explicit(self):
        with tempfile.TemporaryDirectory() as temporary, patch('ultralytics.YOLO') as yolo, \
             contextlib.redirect_stdout(io.StringIO()):
            importlib.reload(downloads)
            yolo.assert_not_called()
            output = Path(temporary) / 'weights'
            paths = downloads.download_models(output, ['yolo26n.pt'])
            self.assertEqual(paths, [output / 'yolo26n.pt'])
            yolo.assert_called_once_with(str(paths[0]))
            self.assertEqual(downloads.DEFAULT_OUTPUT, common.PROJECT_ROOT.parent / 'weights')

    def test_p2_preparation_retains_scale_transfer_and_output_contract(self):
        with tempfile.TemporaryDirectory() as temporary, patch('fineTuning.create_yolo26_p2.YOLO') as yolo, \
             contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            definition = root / 'p2.yaml'
            definition.write_text(yaml.safe_dump(dict(nc=10, backbone=[], head=[])))
            output = create_p2_model(root / 'yolo26s.pt', definition, root / 'output')
            self.assertEqual(output.name, 'yolo26s-p2.pt')
            self.assertEqual(yaml.safe_load((output.parent / 'yolo26s-p2.yaml').read_text())['scale'], 's')
            yolo.return_value.load.assert_called_once_with(str(root / 'yolo26s.pt'))
            yolo.return_value.save.assert_called_once_with(str(output))


if __name__ == '__main__':
    unittest.main()
