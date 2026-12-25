import assert from 'node:assert/strict';
import test from 'node:test';

import { isStopRequest } from '../../static/js/state/stop_request.js';

test('an utterance that only asks for silence is a stop request', () => {
  for (const text of [
    'Dừng.',
    'Thôi!',
    'Im đi',
    'dừng lại',
    'Dừng lại đi.',
    'Thôi, dừng lại đi',
    'thôi thôi',
    'DORA ơi, dừng lại',
    'Đô ra ơi thôi nhé',
    'Im lặng đi DORA',
    'Đừng nói nữa',
    'Thôi được rồi.',
    'Ngừng nói đi',
    'Trật tự',
    'Stop',
    'Rừng.',
    'Di\u0300ng'.replace('Di\u0300', 'Dư\u0300')
  ]) {
    assert.equal(isStopRequest(text), true, text);
  }
});

test('longer or different sentences stay normal turns', () => {
  for (const text of [
    '',
    'DORA ơi',
    'Dừng xe lại',
    'Thôi kể chuyện khác đi',
    'Thôi rồi',
    'Dừng lại là gì',
    'Tại sao xe phải dừng',
    'Im lặng là gì hả DORA',
    'Đừng nói với mẹ nhé',
    'Đừng nói nữa, kể chuyện con mèo đi',
    'Con không thích, thôi',
    'Không',
    'Rừng có con gì',
    'Bến xe buýt dừng ở đâu',
    'Stop the car'
  ]) {
    assert.equal(isStopRequest(text), false, text);
  }
});
