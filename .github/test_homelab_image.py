"""Run the actual workflow gates offline with Python 3, PyYAML, bash and jq."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import yaml


class ImageGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = Path(__file__).with_name('workflows') / 'homelab-stable.yml'
        cls.flow = yaml.safe_load(workflow.read_text())

    def gate(self, job, step, files, *, expected=True, **env):
        command = next(s['run'] for s in self.flow['jobs'][job]['steps'] if s.get('name') == step)
        with tempfile.TemporaryDirectory() as directory:
            for name, data in files.items():
                Path(directory, name).write_text(json.dumps(data) if not isinstance(data, str) else data)
            result = subprocess.run(
                ['bash', '-eo', 'pipefail', '-c', command], cwd=directory,
                env={'PATH': os.environ['PATH'], **self.flow['env'], **env},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode == 0, expected, result.stdout + result.stderr)

    def test_stable_pin(self):
        pin = self.flow['env']
        release = dict(tag_name=pin['UPSTREAM_TAG'], draft=False, prerelease=False)
        for changes, revision, expected in [
            ({}, pin['UPSTREAM_SHA'], True),
            ({'draft': True}, pin['UPSTREAM_SHA'], False),
            ({'prerelease': True}, pin['UPSTREAM_SHA'], False),
            ({'tag_name': 'v99.0.0'}, pin['UPSTREAM_SHA'], False),
            ({}, '0' * 40, False),
        ]:
            with self.subTest(changes=changes, revision=revision):
                self.gate('stable', 'Check stable pin', {
                    'release.json': release | changes, 'commit.json': {'sha': revision},
                }, expected=expected)
        self.gate('stable', 'Check stable pin', {
            'release.json': release | {'tag_name': 'v3.5.0-beta.1'}, 'commit.json': {'sha': pin['UPSTREAM_SHA']},
        }, UPSTREAM_TAG='v3.5.0-beta.1', expected=False)

    def test_regression_must_run(self):
        test = 'test landing::specs::multidisc_release_positions ... '
        for log, passed in [(test + 'ok', True), (test + 'ignored', False), ('running 0 tests', False)]:
            with self.subTest(log=log):
                self.gate('test', 'Require the multidisc regression', {'regression.log': log},
                          RUNNER_TEMP='.', expected=passed)

    def test_all_linux_regressions_must_run(self):
        required = [
            'acquire_downloads::auto_retry_sweep_honors_backoff_newest_wins_and_held_gate',
            'acquire_landing::an_import_stopped_around_its_commit_keeps_its_match',
            'acquire_landing::a_download_into_a_folder_that_keeps_its_own_tags_keeps_them',
            'acquire_landing::a_joined_import_recovers_joined',
            'acquire_landing::a_preference_gives_way_to_the_edition_the_files_complete',
            'acquire_landing::a_fetched_track_joins_the_copy_it_was_fetched_for',
            'acquire_landing::a_flagged_album_takes_an_upgrade_only_from_a_person',
            'acquire_landing::a_shown_edition_is_only_a_preference',
            'acquire_landing::a_song_comes_from_any_edition_of_its_album',
            'acquire_landing::one_plan_and_gate_give_one_outcome_through_every_door',
        ]
        for missing in [None, *required]:
            with self.subTest(missing=missing):
                tests = [name for name in required if name != missing] + ['acquire_downloads::new_case']
                log = ''.join(f'test {name} ... ok\n' for name in tests)
                log += f'test result: ok. {len(tests)} passed; 0 failed; 0 ignored; 0 measured; 97 filtered out'
                self.gate('test', 'Require integration regressions', {'acquire.log': log},
                          RUNNER_TEMP='.', expected=missing is None)
        for ignored in [0, 1]:
            log = ''.join(f'test {name} ... ok\n' for name in required)
            log += f'test result: ok. {len(required)} passed; 0 failed; {ignored} ignored;'
            self.gate('test', 'Require integration regressions', {'acquire.log': log},
                      RUNNER_TEMP='.', expected=not ignored)

    def test_only_missing_tags_may_be_created(self):
        for code in ['200', '401', '403', '404', '500']:
            with self.subTest(code=code):
                self.gate('publish', 'Refuse overwrites', {}, STATUS=code, expected=code == '404')

    def test_pulled_image_identity(self):
        pin = self.flow['env']
        patch = '1' * 40
        digest = 'sha256:' + '2' * 64
        image = {
            'Id': digest, 'Os': 'linux', 'Architecture': 'amd64',
            'Config': {'Labels': {
                'org.opencontainers.image.source': 'https://github.com/jacobpatton/DroppedNeedle',
                'org.opencontainers.image.revision': patch,
                'org.opencontainers.image.version': pin['UPSTREAM_TAG'],
                'io.github.jacobpatton.upstream-revision': pin['UPSTREAM_SHA'],
            }},
        }
        for key in [None, 'Id', 'Architecture', *image['Config']['Labels']]:
            with self.subTest(key=key):
                data = json.loads(json.dumps(image))
                if key in data:
                    data[key] = 'wrong'
                elif key:
                    del data['Config']['Labels'][key]
                self.gate('verify', 'Verify pulled image', {'image.json': [data]},
                          GITHUB_SHA=patch, BUILT_ID=digest, expected=key is None)


if __name__ == '__main__':
    unittest.main()
