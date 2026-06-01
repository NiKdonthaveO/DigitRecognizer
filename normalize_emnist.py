import csv

INPUT_CSV = "emnist-digits-test.csv" 
OUTPUT_CSV = "emnist_normalized_test.csv"

def fix_emnist_rotation():
    print(f"Opening {INPUT_CSV} to fix rotations...")
    
    with open(INPUT_CSV, 'r') as infile, open(OUTPUT_CSV, 'w', newline='') as outfile:
        reader = csv.reader(infile)
        writer = csv.writer(outfile)
        
        row_count = 0
        
        for row in reader:
            label = row[0]
            pixels = row[1:]
            
            grid = []
            for i in range(28):
                row_pixels = pixels[i*28 : (i+1)*28]
                grid.append(row_pixels)
                
            fixed_pixels = []
            for i in range(28):
                for j in range(28):
                    fixed_pixels.append(grid[j][i])
                    
            writer.writerow([label] + fixed_pixels)
            
            row_count += 1
            if row_count % 10000 == 0:
                print(f"Processed {row_count} images...")

    print(f"Fixed dataset saved as {OUTPUT_CSV}")

if __name__ == "__main__":
    fix_emnist_rotation()