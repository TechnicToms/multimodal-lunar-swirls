function info = extract_line_info(line)
% extract_num_lines Extracts the number of lines from a string.
%
%   Inputs:
%       line: String containing the number of lines.
%
%   Outputs:
%       info: The extracted number of lines.

    % Find the index of the '=' character
    equal_index = strfind(line, '='); 

    % Extract the substring after the '=' character
    substring = line(equal_index+1:end); 

    % Remove leading and trailing whitespace
    substring = strtrim(substring); 

    % Convert the substring to a number
    info = substring; 
end
