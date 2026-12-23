import base64
import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deploy/scanner/upload-service'))
import server as uploads  # noqa: E402

JPEG = b'\xff\xd8' + b'x' * 500 + b'\xff\xd9'
CAPTURE = {'kind': 'scanner_capture', 'detections': [{'card': 1}], 'page': 3}
FEEDBACK = {'kind': 'user_selected_identity', 'page': 1, 'card_number': 2, 'crop_jpeg_base64': base64.b64encode(JPEG).decode()}


class UploadServiceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        for name, value in {'DATA_DIR': self.data, '_used': 0, '_requests': {}}.items():
            patch = mock.patch.object(uploads, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.log = mock.patch('builtins.print').start()
        self.addCleanup(mock.patch.stopall)
        self.http = ThreadingHTTPServer(('127.0.0.1', 0), uploads.Handler)
        threading.Thread(target=self.http.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def post(self, path, body, content_type, client='198.51.100.1'):
        connection = http.client.HTTPConnection('127.0.0.1', self.http.server_port, timeout=10)
        self.addCleanup(connection.close)
        connection.request('POST', path, body, {'Content-Type': content_type, 'X-Forwarded-For': f'{client}, 172.18.0.2'})
        return connection.getresponse().status

    def capture(self, body=JPEG, meta=CAPTURE, **kwargs):
        return self.post('/api/capture?meta=' + quote(json.dumps(meta)), body, 'image/jpeg', **kwargs)

    def feedback(self, record=FEEDBACK, **kwargs):
        return self.post('/api/feedback', json.dumps(record), 'application/json', **kwargs)

    def stall(self, sent=b'\xff\xd8'):
        s = socket.create_connection(('127.0.0.1', self.http.server_port), timeout=10)
        self.addCleanup(s.close)
        s.sendall(b'POST /api/capture?meta=' + quote(json.dumps(CAPTURE)).encode() + b' HTTP/1.1\r\nHost: x\r\n'
                  b'Content-Type: image/jpeg\r\nContent-Length: 7000000\r\n\r\n' + sent)
        return s

    def stored(self):
        return sorted(p.suffix for p in self.data.rglob('*') if p.is_file())

    def test_stores_captures_and_feedback_with_their_record(self):
        self.assertEqual(self.capture(), 204)
        self.assertEqual(self.feedback(), 204)
        self.assertEqual(self.stored(), ['.jpg', '.jpg', '.json', '.json'])
        record = json.loads(next(self.data.glob('feedback/*/*_p1_c2.json')).read_text())
        self.assertNotIn('crop_jpeg_base64', record)
        self.assertEqual((next(self.data.glob('feedback/*')) / record['image']).read_bytes(), JPEG)

    def test_rejects_invalid_uploads_and_gives_their_quota_back(self):
        nested = '[' * 100_000
        for status in (self.capture(b'not a jpeg'), self.capture(meta={'kind': 'other'}), self.capture(b''),
                       self.feedback({**FEEDBACK, 'crop_jpeg_base64': 5}), self.feedback({**FEEDBACK, 'crop_jpeg_base64': '%'}),
                       self.post('/api/feedback', nested, 'application/json'), self.post('/api/feedback', '{', 'application/json')):
            self.assertEqual(status, 400)
        self.assertEqual((self.stored(), uploads._used), ([], 0))

    def test_checks_size_rate_and_quota_before_reading_the_body(self):
        with mock.patch.object(uploads.Handler, 'body', side_effect=AssertionError('body was read')):
            with mock.patch.object(uploads, 'MAX_CAPTURE_BYTES', 100):
                self.assertEqual(self.capture(), 400)
            with mock.patch.object(uploads, 'QUOTA_BYTES', 100):
                self.assertEqual(self.capture(), 507)
            with mock.patch.object(uploads, 'PER_CLIENT_PER_HOUR', 0):
                self.assertEqual(self.capture(), 429)

    def test_rate_limit_is_per_visitor(self):
        with mock.patch.object(uploads, 'PER_CLIENT_PER_HOUR', 2):
            self.assertEqual([self.capture() for _ in range(3)], [204, 204, 429])
            self.assertEqual(self.capture(client='198.51.100.2'), 204)

    def test_stalled_uploads_are_limited_and_dropped(self):
        with mock.patch.object(uploads.Handler, 'timeout', 1):
            stalled = [self.stall() for _ in range(uploads.MAX_ACTIVE)]
            time.sleep(0.3)
            self.assertEqual(self.capture(), 503)
            self.assertIn(b' 408 ', stalled[0].recv(100))
            time.sleep(0.3)
            self.assertEqual(self.capture(), 204)
        self.assertEqual(uploads._used, len(JPEG))

    def test_a_trickling_upload_ends_at_the_time_limit(self):
        with mock.patch.object(uploads, 'BODY_SECONDS', 0.5):
            s = self.stall()
            for _ in range(8):
                time.sleep(0.1)
                try:
                    s.sendall(b'x')
                except OSError:
                    break
            self.assertIn(b' 408 ', s.recv(100))


if __name__ == '__main__':
    unittest.main()
