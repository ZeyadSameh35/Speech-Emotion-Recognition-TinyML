"""
Convert TFLite model to C header file for Pico W deployment
This creates a C array that can be included in Arduino/C++ projects
"""

import os

def convert_to_c_header(tflite_path, output_path):
    """
    Convert TFLite model file to C header array
    
    Args:
        tflite_path: Path to .tflite file
        output_path: Path to output .h file
    """
    # Read the TFLite model
    with open(tflite_path, 'rb') as f:
        model_data = f.read()
    
    model_size = len(model_data)
    
    # Create variable name from filename
    var_name = os.path.basename(tflite_path).replace('.', '_').replace('-', '_')
    
    # Write C header file
    with open(output_path, 'w') as f:
        f.write(f"// Auto-generated C header for TFLite model\n")
        f.write(f"// Model: {os.path.basename(tflite_path)}\n")
        f.write(f"// Size: {model_size} bytes ({model_size/1024:.2f} KB)\n\n")
        
        f.write(f"#ifndef _{var_name.upper()}_H_\n")
        f.write(f"#define _{var_name.upper()}_H_\n\n")
        
        f.write(f"const unsigned char {var_name}[] = {{\n  ")
        
        # Write bytes in rows of 12
        for i, byte in enumerate(model_data):
            f.write(f"0x{byte:02x}")
            
            if i < model_size - 1:
                f.write(", ")
                
            # New line every 12 bytes
            if (i + 1) % 12 == 0 and i < model_size - 1:
                f.write("\n  ")
        
        f.write(f"\n}};\n")
        f.write(f"const unsigned int {var_name}_len = {model_size};\n\n")
        f.write(f"#endif  // _{var_name.upper()}_H_\n")
    
    print(f"✓ Converted {tflite_path}")
    print(f"✓ Output: {output_path}")
    print(f"✓ Model size: {model_size} bytes ({model_size/1024:.2f} KB)")
    print(f"\nVariable names in header:")
    print(f"  Array: {var_name}[]")
    print(f"  Length: {var_name}_len")

if __name__ == "__main__":
    # Convert the quantized model
    tflite_model = "output/Models/excitement_detector_quant.tflite"
    output_header = "model_data.h"
    
    if not os.path.exists(tflite_model):
        print(f"Error: {tflite_model} not found!")
        print("Run convert_to_tflite.py first to generate the model.")
        exit(1)
    
    convert_to_c_header(tflite_model, output_header)
    
    print("\n" + "="*60)
    print("Next steps:")
    print("1. Copy model_data.h to your Arduino/Pico project folder")
    print("2. Include it in your main sketch: #include \"model_data.h\"")
    print("3. Load model: model = tflite::GetModel(excitement_detector_quant_tflite);")
    print("4. Follow PICO_W_DEPLOYMENT.md for complete setup")
    print("="*60)
