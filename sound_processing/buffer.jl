using Rocket
using DataStructures
using SampledSignals
using RxEnvironments
using PortAudio

l = ReentrantLock()

struct BufferedSound <: SampleSource
    buffer::MutableLinkedList{Float64}
    max_buffer_size::Int
    samplerate::Int
end

BufferedSound(samplerate) =
    BufferedSound(MutableLinkedList{Float64}(zeros(samplerate)...), samplerate, samplerate)
Base.show(io::IO, source::BufferedSound) =
    print(io, "BufferedSound($(length(source.buffer)))")

Base.push!(source::BufferedSound, sample::Float64) = begin
    if length(source) >= source.max_buffer_size
        lock(l) do
            popfirst!(source.buffer)
        end
    end
    lock(l) do
        push!(source.buffer, sample)
    end
end

Base.length(source::BufferedSound) = length(source.buffer)

SampledSignals.samplerate(s::BufferedSound) = s.samplerate
SampledSignals.nchannels(::BufferedSound) = 1
Base.eltype(::BufferedSound) = Float64

function SampledSignals.unsafe_read!(
    source::BufferedSound,
    buf::AbstractArray,
    frameoffset,
    framecount,
)
    for i = 1:framecount
        lock(l) do
            buf[frameoffset+i] = popfirst!(source.buffer)
        end
    end
    return framecount
end

mutable struct SoundBufferActor <: Rocket.Actor{Any}
    sound::BufferedSound
    stream::PortAudioStream
    sub::Any
end

SoundBufferActor(samplerate) =
    SoundBufferActor(BufferedSound(samplerate), PortAudioStream(0, 1), nothing)

Rocket.on_next!(
    actor::SoundBufferActor,
    sample::RxEnvironments.Observation{E,D},
) where {E,D} = begin
    for elem in RxEnvironments.data(sample)
        push!(actor.sound, elem)
    end
end
Rocket.on_next!(actor::SoundBufferActor, sample) = nothing

listen(actor::SoundBufferActor) = @async write(actor.stream, actor.sound)
stop(actor::SoundBufferActor) = begin
    close(actor.stream)
    unsubscribe!(actor.sub)
end
