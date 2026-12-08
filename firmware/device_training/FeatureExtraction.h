
#ifndef FEATURE_EXTRACTION_H
#define FEATURE_EXTRACTION_H

#include <stdint.h>
#include <math.h>

namespace FeatureExtraction {

    // Audio and feature extraction settings
    static const int SAMPLE_RATE = 16000; // matching the microphone sampling rate
    static const int AUDIO_LENGTH = 16000; // Number of audio samples in the input signal, matching 1 second at 16 kHz

    static const int FFT_SIZE = 512; // Size of the FFT window for spectral analysis
    static const int HOP_SIZE = 256; // Hop size for the STFT, determines overlap between consecutive FFT windows
    static const int NUM_BINS = FFT_SIZE / 2 + 1; // Number of frequency bins in the FFT output

    static const int NUM_MEL = 32; // Number of Mel filter banks.
    // Number of frames for the STFT given the audio length, FFT size, and hop size
    static const int NUM_FRAMES = 1 + (AUDIO_LENGTH - FFT_SIZE) / HOP_SIZE; 

    static const float F_MIN = 40.0f;   // Minimum frequency for Mel filter banks
    static const float F_MAX = 8000.0f; // Maximum frequency for Mel filter banks
    static const float EPSILON = 1e-6f; // Small constant to avoid numerical issues
    static const float TWO_PI = 6.28318530718f; // 2 * pi, used in FFT calculations

    // Precomputed values, initialized on the first extraction
    static float window[FFT_SIZE];
    static float melEdges[NUM_MEL + 2];
    static bool initialized = false;


    // Convert frequency in Hz to the Mel scale
    static float hzToMel(float frequency) 
    {
        return 2595.0f * log10f(1.0f + frequency / 700.0f);
    }


    // Convert the Mel scale back to frequency in Hz
    static float melToHz(float mel) 
    {
        return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
    }


    // Calculate the Hann window and Mel filter boundaries
    static void initialize() 
    {

        // Hann window: denominator is FFT_SIZE, matching Python (these are overlapped windows with 50% overlap)
        for (int n = 0; n < FFT_SIZE; n++) 
        {
            window[n] = 0.5f - 0.5f * cosf(TWO_PI * n / FFT_SIZE);
        }

        // Equally spaced points on the Mel scale
        float melMin = hzToMel(F_MIN); // Convert the minimum frequency to the Mel scale
        float melMax = hzToMel(F_MAX); // Convert the maximum frequency to the Mel scale

        for (int i = 0; i < NUM_MEL + 2; i++) 
        {
            // Linearly interpolate between melMin and melMax
            float mel = melMin + (melMax - melMin) * i / (NUM_MEL + 1);
            melEdges[i] = melToHz(mel);
        }

        initialized = true;
    }


    // In-place, forward, complex radix-2 FFT
    // The input is real-valued, so the imaginary part starts at zero
    static void fft(float real[], float imag[]) 
    {

        // Bit-reversal permutation.
        int j = 0;

        for (int i = 1; i < FFT_SIZE; i++) 
        {
            int bit = FFT_SIZE >> 1; // Start with the highest bit for bit-reversal , shift down to process lower bits in subsequent iterations

            while (j & bit) 
            {
                j ^= bit; // Toggle the current bit(adding together with previous toggles)
                bit >>= 1; // Move to the next lower bit for the bit-reversal check
            }

            j ^= bit; // Final toggle for the current index to complete the bit-reversal mapping

            if (i < j) // bit reversal is symmetric, we only need to swap once for each pair of indices
            {
                float temp = real[i]; // Store the current real part temporarily for swapping
                real[i] = real[j];
                real[j] = temp;

                temp = imag[i]; // Store the current imaginary part temporarily for swapping
                imag[i] = imag[j];
                imag[j] = temp;
            }
        }

        // Cooley-Tukey FFT stages
        // start from the smallest FFT and double the length at each stage until the full FFT size is reached
        for (int length = 2; length <= FFT_SIZE; length <<= 1) 
        {

            int halfLength = length / 2;
            float angle = -TWO_PI / length;

            float wLengthReal = cosf(angle);
            float wLengthImag = sinf(angle);

            for (int start = 0; start < FFT_SIZE; start += length) 
            // Iterate over each FFT segment of the current length, and perform the butterfly computations
            // for the Cooley-Tukey FFT algorithm
            { 

                float wReal = 1.0f;
                float wImag = 0.0f;

                for (int k = 0; k < halfLength; k++) 
                // Perform the butterfly computation for each pair of even and odd indices
                // within the current FFT segment
                {

                    int even = start + k; // Index of the even element in the butterfly
                    int odd = even + halfLength; // Index of the odd element in the butterfly

                    float oddReal = real[odd] * wReal - imag[odd] * wImag; // Real part of the odd element after applying the twiddle factor

                    float oddImag = real[odd] * wImag + imag[odd] * wReal; // Imaginary part of the odd element after applying the twiddle factor

                    real[odd] = real[even] - oddReal; // Update the real part of the odd element
                    imag[odd] = imag[even] - oddImag; // Update the imaginary part of the odd element

                    real[even] += oddReal; // Update the real part of the even element
                    imag[even] += oddImag; // Update the imaginary part of the even element

                    // Advance the twiddle factor for the next iteration within the current FFT segment
                    float nextWReal =  wReal * wLengthReal - wImag * wLengthImag; // Compute the next real part of the twiddle factor

                    wImag = wReal * wLengthImag + wImag * wLengthReal; // Compute the next imaginary part of the twiddle factor

                    wReal = nextWReal; // Update the real part of the twiddle factor for the next iteration
                }
            }
        }
    }


    // Calculate the 32 unnormalized log-Mel features
    // Input:  16000 signed 16-bit PCM samples
    // Output: 32 floating-point features
    static void extractFeatures(
        const int16_t audio[AUDIO_LENGTH],
        float features[NUM_MEL]
    ) {

        if (!initialized) // check if the feature extraction has been initialized
        { 
            initialize();
        }

        // Temporary FFT buffers
        float real[FFT_SIZE];
        float imag[FFT_SIZE];

        // Accumulated log energy for each Mel band
        float accumulated[NUM_MEL] = {0.0f}; // put all to 0

        // Process all overlapping frames
        for (int frame = 0; frame < NUM_FRAMES; frame++) 
        {

            int frameStart = frame * HOP_SIZE; 

            // Convert PCM to float and apply Hann window
            for (int n = 0; n < FFT_SIZE; n++)
            {
                real[n] = (static_cast<float>(audio[frameStart + n]) / 32768.0f) * window[n]; // Apply Hann window to the audio sample
                imag[n] = 0.0f;
            }

            // Calculate FFT
            fft(real, imag);

            // Calculate power spectrum and Mel-band energies
            for (int m = 0; m < NUM_MEL; m++) 
            {//number of mel edges are NUM_MEL + 2

                float low = melEdges[m];
                float mid = melEdges[m + 1];
                float high = melEdges[m + 2];

                float melEnergy = 0.0f;

                for (int bin = 0; bin < NUM_BINS; bin++)  //calculate the mel filter energy contribution from each FFT bin
                {

                    float frequency = static_cast<float>(bin) * SAMPLE_RATE / FFT_SIZE; // Convert bin index to frequency in Hz for the current FFT bin

                    float rise = (frequency - low) / (mid - low); // Linear interpolation for the rising edge of the Mel filter
                    float fall = (high - frequency) / (high - mid); // Linear interpolation for the falling edge of the Mel filter

                    float weight = fminf(rise, fall); // The weight of the current FFT bin for this Mel filter

                    if (weight < 0.0f) // If the weight is negative, it means the frequency is outside the Mel filter range
                    {
                        weight = 0.0f;
                    }

                    // Squared magnitude of the FFT bin.
                    float power = real[bin] * real[bin] + imag[bin] * imag[bin]; // Compute the squared magnitude of the FFT bin

                    melEnergy += power * weight; // Accumulate the weighted power for the current Mel band
                }

                // log Mel energy, adding a small epsilon to avoid taking the logarithm of zero
                // it cannot be lower than zero as we clipped negative weights to zero
                accumulated[m] += logf(melEnergy + EPSILON); // put the log Mel energy for this frame into the accumulated sum for the current Mel band
            }
        }

        // Average each Mel band over all frames
        float overallMean = 0.0f;

        for (int m = 0; m < NUM_MEL; m++) // for each Mel band, calculate the average over all frames
        {
            features[m] = accumulated[m] / NUM_FRAMES; // the feature for the current Mel band is the average log Mel energy over all frames
            overallMean += features[m]; // accumulate the sum of the features to later compute the overall mean across all Mel bands
        }

        // Remove the mean across all 32 bands
        overallMean /= NUM_MEL; // compute the mean of the features across all Mel bands

        for (int m = 0; m < NUM_MEL; m++) // for each Mel band, subtract the overall mean to normalize the features
        {
            features[m] -= overallMean; 
        }
    }

} 

#endif
