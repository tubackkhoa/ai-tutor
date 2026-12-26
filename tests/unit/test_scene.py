from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from tutor.adapters.identity.json_profile import JsonOwnerProfileRepository
from tutor.adapters.identity.onnx_speaker import OnnxVoiceEmbedder, loudest_part
from tutor.application import scene as scene_module
from tutor.application.owner_identity import Mood, OwnerIdentity, Speaker
from tutor.application.scene import Hearing, SceneTracker, read_levels
from tutor.config import Settings
from tutor.domain.name_call import GUEST_NAME_CALL_GUIDANCE
from tutor.domain.sharing import MemoryScope
from tutor.orchestration.dialogue_flow import DialogueFlow, Moment
from tutor.ports.identity import FaceReading

RATE = 16_000


def _clip(
    path: Path, noise: float, *, voice: float = 0.2, seconds: float = 3.0
) -> Path:
    """Tone bursts (a stand-in for syllables) over steady noise."""
    rng = np.random.default_rng(0)
    time = np.arange(int(RATE * seconds)) / RATE
    talking = (time > 0.35) & (time < seconds - 0.35)
    samples = np.sin(time * 1400) * (talking & (np.sin(time * 18) > -0.6))
    samples *= voice / np.sqrt(np.square(samples[talking]).mean())
    samples = samples + rng.standard_normal(len(time)) * noise
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return path


class _Voices:
    model_id = "fake"

    def __init__(self) -> None:
        self.vector = (1.0, 0.0)
        self.calls = 0

    def embed(self, wav_path: Path) -> tuple[float, ...]:
        self.calls += 1
        return self.vector


class _Faces:
    def __init__(self) -> None:
        self.found: list[tuple[float, ...]] = [(1.0, 0.0)]
        self.expressions: dict[str, float] = {}
        self.calls = 0

    def read_faces(self, image: bytes) -> list[FaceReading]:
        self.calls += 1
        return [FaceReading(vector, self.expressions) for vector in self.found]


def _identity(tmp_path: Path) -> tuple[OwnerIdentity, _Voices, _Faces]:
    voices, faces = _Voices(), _Faces()
    repository = JsonOwnerProfileRepository(tmp_path / "identity/owner.json")
    return OwnerIdentity(repository, voices, faces), voices, faces


@pytest.mark.parametrize("ratio", [0.05, 0.5, 0.75, 1.0])
def test_noise_ratio_is_background_over_voice(tmp_path: Path, ratio: float) -> None:
    levels = read_levels(_clip(tmp_path / "a.wav", 0.2 * ratio))

    assert levels is not None
    assert levels.noise_ratio == pytest.approx(ratio, abs=0.12)


def test_noise_reminder_is_given_once_in_a_while() -> None:
    now = [0.0]
    scene = SceneTracker(clock=lambda: now[0])
    loud = Hearing(noise_ratio=0.8)

    assert "very noisy" in scene.guidance("c", loud)
    assert "very noisy" not in scene.guidance("c", loud)
    # A turn that was not heard at all is answered sooner.
    now[0] = 40.0
    assert not scene.should_remind_noise("c", loud)
    assert scene.should_remind_noise("c", loud, every=30.0)
    now[0] = 230.0
    assert "very noisy" in scene.guidance("c", loud)


def test_recognizer_doubt_counts_as_noise_only_with_some_background() -> None:
    assert Hearing(noise_ratio=0.5, confidence=-0.25).too_noisy
    assert not Hearing(noise_ratio=0.1, confidence=-0.25).too_noisy
    assert not Hearing(noise_ratio=0.5, confidence=-0.08).too_noisy
    assert "not hear this turn clearly" in SceneTracker().guidance(
        "c", Hearing(confidence=-0.25)
    )


def test_nothing_is_analyzed_before_enrollment(tmp_path: Path) -> None:
    identity, voices, faces = _identity(tmp_path)
    scene = SceneTracker(identity)

    hearing = scene.listen(_clip(tmp_path / "a.wav", 0.0))

    assert hearing.speaker is None and scene.look("c", b"jpeg") is None
    assert voices.calls == faces.calls == 0
    assert scene.guidance("c", hearing) == ""


def test_music_behind_the_owner_asks_for_less_likeness(tmp_path: Path) -> None:
    identity, voices, _ = _identity(tmp_path)
    clip = _clip(tmp_path / "a.wav", 0.005)
    identity.enroll_voice(clip, voiced_seconds=2.0)

    def who(score: float, *, voiced: float = 2.0, noise: float = 0.0) -> Speaker:
        voices.vector = (score, (1 - score**2) ** 0.5)
        match = identity.who_spoke(clip, voiced_seconds=voiced, noise_ratio=noise)
        assert match is not None
        return match.speaker

    assert who(0.37) is Speaker.UNSURE
    assert who(0.37, noise=0.25) is Speaker.OWNER
    assert who(0.32, noise=0.25) is Speaker.UNSURE
    assert who(0.32, noise=0.6) is Speaker.OWNER
    assert who(0.10, noise=0.6) is Speaker.OTHER
    # Loud music hides how long someone spoke: enough to know the owner by, not
    # to rule the owner out.
    assert who(0.50, voiced=0.3, noise=0.9) is Speaker.OWNER
    assert who(0.10, voiced=0.3, noise=0.9) is Speaker.UNSURE
    # A short clip in quiet, too: "Mình là ai?" is half a second of voice.
    assert who(0.90, voiced=0.3) is Speaker.OWNER
    assert who(0.34, voiced=0.3) is Speaker.UNSURE
    assert who(0.05, voiced=0.3) is Speaker.UNSURE
    assert who(0.90, voiced=0.1) is Speaker.UNSURE


def test_owner_and_stranger_are_told_apart(tmp_path: Path) -> None:
    identity, voices, _ = _identity(tmp_path)
    scene = SceneTracker(identity)
    clip = _clip(tmp_path / "a.wav", 0.005)
    assert identity.enroll_voice(clip, voiced_seconds=2.0) == 1

    assert scene.listen(clip).speaker is Speaker.OWNER
    voices.vector = (0.27, 0.963)
    # Similar is not enough in a clear clip; a short or noisy one proves little.
    assert scene.listen(clip).speaker is Speaker.OTHER
    for voiced, noise in ((1.0, 0.0), (2.0, 0.6)):
        match = identity.who_spoke(clip, voiced_seconds=voiced, noise_ratio=noise)
        speaker = match.speaker if match else None
        assert speaker is Speaker.UNSURE
    voices.vector = (0.0, 1.0)
    stranger = scene.listen(clip)
    assert stranger.stranger
    guidance = scene.guidance("c", stranger, scope=MemoryScope.OPEN)
    assert "not your owner's" in guidance and "at most 12 words" in guidance
    # The group stays in mind when the owner speaks next.
    assert "Other people are around" in scene.guidance(
        "c", Hearing(speaker=Speaker.OWNER)
    )


def test_enrollment_rejects_short_and_different_voices(tmp_path: Path) -> None:
    identity, voices, faces = _identity(tmp_path)
    with pytest.raises(ValueError, match="ngắn"):
        identity.enroll_voice(tmp_path / "a.wav", voiced_seconds=0.5)
    identity.enroll_voice(tmp_path / "a.wav", voiced_seconds=2.0)
    voices.vector = (0.0, 1.0)
    with pytest.raises(ValueError, match="khác"):
        identity.enroll_voice(tmp_path / "a.wav", voiced_seconds=2.0)
    faces.found = [(1.0, 0.0), (0.0, 1.0)]
    with pytest.raises(ValueError, match="nhiều"):
        identity.enroll_face(b"jpeg")


def test_faces_in_view_change_how_dora_talks(tmp_path: Path) -> None:
    now = [100.0]
    identity, _, faces = _identity(tmp_path)
    scene = SceneTracker(identity, clock=lambda: now[0])
    identity.enroll_face(b"jpeg")

    scene.look("c", b"jpeg")
    assert "alone with you" in scene.guidance("c", Hearing())
    assert "là chủ nhân" in scene.guidance("c", Hearing())
    faces.found = [(1.0, 0.0), (0.0, 1.0)]
    scene.look("c", b"jpeg")
    assert "Other people are around" in scene.guidance("c", Hearing())
    # An uploaded picture says nothing about who is there now.
    faces.found = [(1.0, 0.0)]
    scene.look("c", b"jpeg", live=False)
    assert "1 người khác" in scene.guidance("c", Hearing())
    now[0] += 91
    assert scene.guidance("c", Hearing()) == ""


def test_profile_file_is_private_and_can_be_deleted(tmp_path: Path) -> None:
    identity, _, _ = _identity(tmp_path)
    path = tmp_path / "identity/owner.json"
    identity.enroll_voice(tmp_path / "a.wav", voiced_seconds=2.0)
    assert path.stat().st_mode & 0o777 == 0o600
    assert _identity(tmp_path)[0].profile.voices == ((1.0, 0.0),)

    identity.forget()

    assert not path.exists() and identity.profile.voices == ()


def test_dora_asks_once_about_a_lasting_mood_of_the_owner(tmp_path: Path) -> None:
    now = [100.0]
    identity, _, faces = _identity(tmp_path)
    scene = SceneTracker(identity, clock=lambda: now[0])
    identity.enroll_face(b"jpeg")

    def look(**expressions: float) -> Mood | None:
        faces.expressions = expressions
        scene.look("c", b"jpeg")
        return scene.mood_to_ask_about("c")

    assert look(happy=0.95) is None  # one frame is not a mood
    assert look(happy=0.95) is Mood.LAUGHING
    scene.asked_about("c", Mood.LAUGHING)
    assert look(happy=0.95) is None
    # Laughter that turns to tears is worth asking about right away, but once.
    look(sad=0.7)
    assert look(sad=0.7) is Mood.SAD
    scene.asked_about("c", Mood.SAD)
    assert look(sad=0.7) is None
    now[0] += 200
    assert look(sad=0.7) is Mood.SAD
    # The vision model disagreed: check again sooner than after a real question.
    scene.asked_about("c", Mood.SAD)
    scene.mood_was_wrong("c")
    now[0] += 50
    assert look(sad=0.7) is Mood.SAD

    # Someone else's face never makes DORA speak up.
    faces.found = [(0.0, 1.0)]
    look(sad=0.9)
    assert look(sad=0.9) is None


def test_guest_guidance_holds_no_whole_sentence_to_repeat() -> None:
    # A ready sentence came back word for word in every reply (2026-12-26).
    for sentence in ("để mình nghĩ xem nhé", "để bạn ấy tự kể thì vui hơn"):
        assert sentence not in scene_module.GUEST_GUIDANCE
        assert sentence not in scene_module.UNSURE_GUIDANCE
        assert sentence not in scene_module.ABOUT_OWNER_GUIDANCE
        assert sentence not in GUEST_NAME_CALL_GUIDANCE


def test_samples_of_an_earlier_voice_model_prove_nothing(tmp_path: Path) -> None:
    identity, voices, _ = _identity(tmp_path)
    clip = _clip(tmp_path / "a.wav", 0.005)
    identity.enroll_voice(clip, voiced_seconds=2.0)
    identity.enroll_face(b"jpeg")
    voices.model_id = "newer"
    voices.vector = (0.0, 1.0)
    scene = SceneTracker(identity)

    hearing = scene.listen(clip)

    # Not "nobody enrolled": that would open the owner's memories to everyone.
    assert identity.voice_outdated and hearing.speaker is Speaker.UNSURE
    assert scene.memory_scope("c", hearing) is MemoryScope.OPEN
    # The first new sample replaces the old ones; the face stays.
    assert identity.enroll_voice(clip, voiced_seconds=2.0) == 1
    assert not identity.voice_outdated and len(identity.profile.faces) == 1
    assert scene.listen(clip).speaker is Speaker.OWNER


def test_a_likely_owner_counts_only_right_after_the_owner(tmp_path: Path) -> None:
    identity, voices, _ = _identity(tmp_path)
    clip = _clip(tmp_path / "a.wav", 0.005)
    identity.enroll_voice(clip, voiced_seconds=2.0)
    now = 0.0
    scene = SceneTracker(identity, clock=lambda: now)
    voices.vector = (0.35, 0.937)
    likely = scene.listen(clip)

    assert likely.speaker is Speaker.UNSURE
    assert scene.memory_scope("c", likely) is MemoryScope.OPEN
    scene.heard("c", Hearing(speaker=Speaker.OWNER))
    assert scene.memory_scope("c", likely) is MemoryScope.ALL
    now = 21.0
    assert scene.memory_scope("c", likely) is MemoryScope.OPEN
    scene.heard("c", Hearing(speaker=Speaker.OTHER))
    scene.heard("c", Hearing(speaker=Speaker.OWNER))
    assert scene.memory_scope("c", likely) is MemoryScope.OPEN


def test_the_voice_model_judges_the_loudest_part() -> None:
    samples = np.zeros(16_000 * 8, dtype=np.float32)
    samples[16_000 * 5 : 16_000 * 7] = 0.3

    part = loudest_part(samples)

    assert len(part) == 16_000 * 3 and np.count_nonzero(part) == 16_000 * 2


def test_the_shipped_voice_model_runs(tmp_path: Path) -> None:
    embedder = OnnxVoiceEmbedder(Settings.from_env(env={}).speaker_model)

    vector = np.array(embedder.embed(_clip(tmp_path / "a.wav", 0.005)))

    assert vector.shape == (192,) and np.linalg.norm(vector) == pytest.approx(1.0)


UNSURE = Hearing(speaker=Speaker.UNSURE, speaker_score=0.3, voiced_seconds=2.0)


def test_voice_and_face_together_confirm_the_owner(tmp_path: Path) -> None:
    identity, _, faces = _identity(tmp_path)
    identity.enroll_face(b"jpeg")
    now = 100.0
    scene = SceneTracker(identity, clock=lambda: now)

    def scope(hearing: Hearing = UNSURE) -> MemoryScope:
        return scene.memory_scope("c", hearing)

    assert scope() is MemoryScope.OPEN
    scene.look("c", b"jpeg")
    assert scope() is MemoryScope.ALL
    # The two disagree: a voice that is clearly another's, or hardly alike.
    assert scope(Hearing(speaker=Speaker.OTHER)) is MemoryScope.OPEN
    low = Hearing(speaker=Speaker.UNSURE, speaker_score=0.05, voiced_seconds=0.4)
    assert scope(low) is MemoryScope.OPEN
    now += 16
    assert scope() is MemoryScope.OPEN, "an old picture proves nothing"
    faces.found = [(1.0, 0.0), (0.0, 1.0)]
    scene.look("c", b"jpeg")
    assert scope() is MemoryScope.OPEN, "somebody else is there too"
    faces.found = [(1.0, 0.0)]
    scene.look("c", b"jpeg")
    scene.heard("c", Hearing(speaker=Speaker.OTHER))
    assert scope() is MemoryScope.OPEN, "another voice was just heard"


def test_recognition_says_only_what_was_really_checked(tmp_path: Path) -> None:
    identity, _, _ = _identity(tmp_path)
    scene = SceneTracker(identity)

    def said(hearing: Hearing, scope: MemoryScope, camera_on: bool = False) -> str:
        return scene.recognition("c", hearing, scope, camera_on=camera_on, name="Minh")

    owner = Hearing(speaker=Speaker.OWNER)
    nothing = said(Hearing(), MemoryScope.ALL)
    assert "not registered a voice" in nothing and "not registered a face" in nothing
    assert "not by voice or face" in nothing
    identity.enroll_voice(_clip(tmp_path / "a.wav", 0.005), voiced_seconds=2.0)
    identity.enroll_face(b"jpeg")
    assert "it matches" in said(owner, MemoryScope.ALL)
    assert "your owner, Minh" in said(owner, MemoryScope.ALL)
    assert "heard no voice" in said(Hearing(typed=True), MemoryScope.ALL)
    assert "camera is off" in said(owner, MemoryScope.ALL)
    assert "no face in front" in said(owner, MemoryScope.ALL, camera_on=True)
    scene.look("c", b"jpeg")
    assert "là chủ nhân" in said(owner, MemoryScope.ALL, camera_on=True)
    for speaker in (Speaker.OTHER, Speaker.UNSURE):
        assert "Minh" not in said(Hearing(speaker=speaker), MemoryScope.OPEN)


def test_history_tells_the_owner_who_said_what() -> None:
    scene = SceneTracker()
    history = [
        {"role": "user", "content": "mình thích hoa"},
        {"role": "assistant", "content": "Đẹp ghê."},
        {"role": "user", "content": "chào"},
    ]
    assert scene.owner_history("c", history) is None
    scene.answered_guest("c", "mình thích hoa", "Đẹp ghê.")
    scene.answered_guest("c", "chào", "Chào bạn.", stranger=False)

    labelled = scene.owner_history("c", history)

    assert labelled is not None
    assert labelled[0]["content"] == f"{scene_module.SOMEBODY_ELSE_SAID} mình thích hoa"
    assert labelled[1] == history[1]
    assert labelled[2]["content"] == f"{scene_module.UNSURE_WHO_SAID} chào"


def test_a_story_told_to_a_visitor_does_not_go_on_with_the_owner() -> None:
    scene, flow = SceneTracker(), DialogueFlow()
    story = flow.plan(Moment(text="Kể chuyện đi"))
    scene.talk_planned("c", story, owner=False, worrying=False)
    assert scene.talk_facts("c", owner=False).story_part == 1
    assert scene.talk_facts("c", owner=True).story_part == 0
    # A worrying disclosure counts whoever seemed to say it.
    scene.talk_planned("c", story, owner=False, worrying=True)
    assert scene.talk_facts("c", owner=True).worried
    # Planning a turn that may not count leaves the real conversation alone.
    preview = scene.preview("c")
    preview.talk_planned("c", story, owner=True, worrying=False)
    assert scene.talk_facts("c", owner=True).story_part == 0
    assert scene.talk_facts("c", owner=True).first_today
