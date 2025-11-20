import mido
from mido import Message, MidiFile, MidiTrack, bpm2tempo

# 输出文件名
output_path = "happy_birthday_test.mid"

mid = MidiFile()
track = MidiTrack()
mid.tracks.append(track)

# 设定速度：这里用 120 BPM
bpm = 120
track.append(mido.MetaMessage('set_tempo', tempo=bpm2tempo(bpm)))

# 这里用 C 大调的生日歌旋律（从 C4 开始）
# 音符列表： (midi_note, 时值_拍数)
# 时值这里用 1 表示四分音符，1.5 表示带点四分音符等
notes_beats = [
    # Happy birthday to you
    ('G4', 0.5), ('G4', 0.5), ('A4', 1.0), ('G4', 1.0), ('C5', 1.0), ('B4', 2.0),
    # Happy birthday to you
    ('G4', 0.5), ('G4', 0.5), ('A4', 1.0), ('G4', 1.0), ('D5', 1.0), ('C5', 2.0),
    # Happy birthday dear XXX
    ('G4', 0.5), ('G4', 0.5), ('G5', 1.0), ('E5', 1.0), ('C5', 1.0), ('B4', 1.0), ('A4', 1.0),
    # Happy birthday to you
    ('F5', 0.5), ('F5', 0.5), ('E5', 1.0), ('C5', 1.0), ('D5', 1.0), ('C5', 2.0),
]

# 简单的音名->midi 映射
pitch_class = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4,
               'F': 5, 'F#': 6, 'G': 7, 'G#': 8,
               'A': 9, 'A#': 10, 'B': 11}

def note_to_midi(name: str) -> int:
    # 例如 'C4', 'G#5'
    note = name[:-1]
    octave = int(name[-1])
    return (octave + 1) * 12 + pitch_class[note]

# 每拍多少 tick，使用默认 ticks_per_beat
ticks_per_beat = mid.ticks_per_beat

current_time_ticks = 0

for name, beats in notes_beats:
    note = note_to_midi(name)
    duration_ticks = int(beats * ticks_per_beat)

    # note_on
    track.append(Message('note_on', note=note, velocity=80, time=current_time_ticks))
    # note_off 在 duration_ticks 之后
    track.append(Message('note_off', note=note, velocity=0, time=duration_ticks))

    # 下一个音符的 delta time 从 0 开始算
    current_time_ticks = 0

# 保存文件
mid.save(output_path)
print(f"已生成 MIDI: {output_path}")
