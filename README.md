# ChannelX promo

A 13 second square promo for ChannelX, an ops and analytics dashboard.

**Deliverable:** `channelx-promo-A.mp4` — 13.000 s, 1080x1080, 60 fps, H.264 High, AAC 48 kHz stereo, 2.1 MB.

One continuous object the whole way through: two words collide and melt into a dot, the dot becomes a card, the card becomes a panel, the panel becomes a device, the device collapses into a blue line, and the line becomes a pixel-mosaic logo.

## Music

The bed is **"Romantic Cinematic Inspiring" by PaulYudin**, published on Pixabay under the Pixabay Content License (royalty free, no attribution required). It was trimmed from 1:09.08, a section hit that lands on a bar line, for exactly 13.00 s, and faded out over the last half second.

Note: Pixabay marks this track as Content ID registered. The licence still covers commercial use, but a YouTube upload can attract a copyright claim on it.

`spare/` holds an alternative cut with an original synthesised bed (B), plus that music on its own. It is a spare, not the chosen version.

## The wordmark

The X in the wordmark is `#ff2a24`. That value is not a guess: it is the product's own stylesheet rule `.wm b{color:#ff2a24}`, applied to `<div class="wm">Channel<b>X</b></div>` on the ChannelX sign-in page. The same red is used on the title card and on the end card, and the end card's mosaic grid carries it block for block. The small "ChannelX" label inside the activity card stays neutral, because that is a UI label rather than the logo.

## The product screen is a placeholder

The phone screen in the promo shows a drawn wireframe, labelled "product screen", until the real ChannelX screenshot arrives.

To swap the real one in: drop it at `build/shot.png` (or `.jpg`), render the frames once, then run `build/swap_shot.sh`. That re-renders the 100 frames the screen occupies and encodes both variants, one clean and one with a small "sample data" pill, using the same audio. Portrait or phone-width screenshots fill the screen; a wide desktop screenshot is shown whole and uncropped over a darkened, blurred copy of itself.

## No real data

Every figure in the promo is a placeholder. The cards carry a "sample data" chip. No ChannelX data of any kind is in this repository.

## Rebuilding

`build/promo.py` is the renderer: Python 3 with numpy, scipy and Pillow, plus ffmpeg. It draws every frame from scratch, no stock assets. Every path in it is relative to the script, so a fresh clone works as-is.

    cd build
    python3 promo.py render 0 780          # writes build/frames/0000.png ... 0779.png
    ffmpeg -framerate 60 -i frames/%04d.png -c:v libx264 -profile:v high \
           -level 4.2 -crf 18 -preset slow -pix_fmt yuv420p video.mp4
    ffmpeg -i video.mp4 -i ../audio/mixA.m4a -map 0:v -map 1:a \
           -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart ../channelx-promo-A.mp4

`python3 promo.py stills 90 460 779` writes single frames to `build/stills/` for a quick look. A full render takes about 2.5 minutes.

`build/frames/` is not committed here. It is a build artefact: the render command above creates it (780 PNGs, 81 MB), and you only need it to re-encode the video.

Audio: `audio/bedA.m4a` is the trimmed music, `audio/mixA.m4a` is the final mix with the sound design on it (both 256 kbps AAC; decode to wav if you prefer). `audio/mix_build.py` rebuilds the mix from a bed, `audio/audio_build.py` trimmed the Pixabay track, `audio/compose_b.py` built the original bed B.

`build/fonts/` carries Inter (SIL Open Font License 1.1), used for every word on screen; the licence text ships with it as `build/fonts/OFL.txt`.

The techniques come from [motion-skill](https://github.com/mostafaibrahem847-sudo/motion-skill): the card montage and shape morph idiom, the 21-curve motion library, and the beat-sheet rules.
