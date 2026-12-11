// The audio comes in pieces (from serial or from the microphone). Every time 256 new
// samples arrive, a 512-sample frame is complete and is processed right away.
// Only the sum of the log energy of each band is kept, never the whole clip.

#include <math.h>
#include <string.h>

#include "features.h"
#include "mel_filters.h"

static const double pi = 3.14159265358979323846;

static float window[N_FFT];        // Hann window
static float cos_table[N_FFT / 2]; // cos and sin values used by the FFT
static float sin_table[N_FFT / 2];
static float frame[N_FFT];         // the last 512 samples
static float re[N_FFT], im[N_FFT]; // FFT input and output (real and imaginary part)
static float band_sum[N_MEL];      // log energy of each band, summed over the frames
static int filled = 0;             // samples currently in frame
static int n_frames = 0;

void features_init()
{
  for (int i = 0; i < N_FFT; i++)
  {
    window[i] = 0.5f - 0.5f * cosf(2 * pi * i / N_FFT);
  }
  for (int i = 0; i < N_FFT / 2; i++)
  {
    cos_table[i] = cosf(2 * pi * i / N_FFT);
    sin_table[i] = sinf(2 * pi * i / N_FFT);
  }
  features_reset();
}

void features_reset()
{
  memset(band_sum, 0, sizeof(band_sum));
  filled = 0;
  n_frames = 0;
}

// FFT of re, im (in place). Radix-2: first reorder the samples, then combine pairs, then groups of 4, 8, ... up to 512
static void fft()
{
  for (int i = 1, j = 0; i < N_FFT; i++)
  {
    int bit = N_FFT >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
    {
      float t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (int len = 2; len <= N_FFT; len *= 2)
  {
    int step = N_FFT / len;
    for (int i = 0; i < N_FFT; i += len)
    {
      for (int k = 0; k < len / 2; k++)
      {
        float c = cos_table[k * step];
        float s = sin_table[k * step];
        int a = i + k;
        int b = i + k + len / 2;
        float t_re = re[b] * c + im[b] * s;
        float t_im = im[b] * c - re[b] * s;
        re[b] = re[a] - t_re;
        im[b] = im[a] - t_im;
        re[a] += t_re;
        im[a] += t_im;
      }
    }
  }
}

static void process_frame()
{
  for (int i = 0; i < N_FFT; i++)
  {
    re[i] = frame[i] * window[i];
    im[i] = 0;
  }
  fft();

  // Energy in each mel band: power of each FFT bin times the triangle weight
  int w = 0;
  for (int m = 0; m < N_MEL; m++)
  {
    float energy = 0;
    for (int j = 0; j < MEL_LENGTH[m]; j++)
    {
      int k = MEL_START[m] + j;
      energy += MEL_WEIGHTS[w++] * (re[k] * re[k] + im[k] * im[k]);
    }
    band_sum[m] += logf(energy + 1e-6f);
  }
  n_frames++;
}

void features_add(const int16_t *samples, int n)
{
  for (int i = 0; i < n; i++)
  {
    frame[filled++] = samples[i] / 32768.0f;
    if (filled == N_FFT)
    {
      process_frame();
      // keep the second half: it is the first half of the next frame
      memmove(frame, frame + HOP, (N_FFT - HOP) * sizeof(float));
      filled = N_FFT - HOP;
    }
  }
}

void features_get(float *out)
{
  float mean = 0;
  for (int m = 0; m < N_MEL; m++)
  {
    out[m] = band_sum[m] / n_frames; // average over time
    mean += out[m] / N_MEL;
  }
  for (int m = 0; m < N_MEL; m++)
  {
    out[m] -= mean; // remove the volume
  }
}
