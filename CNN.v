`timescale 1ns / 1ps

module CNN(
    input         clk,
    input         rstn,
    input  [31:0] doutb,
    output reg        web,
    output reg        enb,
    output reg [31:0] dinb,
    output reg [9:0]  addr,
    output reg        done
);

localparam [9:0] INPUT_BASE  = 10'd16;
localparam [9:0] INTER_BASE  = 10'd512;
localparam [9:0] DEFAULT_OUT = 10'd272;
localparam [9:0] START_WAIT_CYCLES = 10'd12;

localparam S_WAIT        = 5'd0;
localparam S_CFG_REQ     = 5'd1;
localparam S_CFG_CAP     = 5'd2;
localparam S_OUT_REQ     = 5'd3;
localparam S_OUT_CAP     = 5'd4;
localparam S_BIAS0_REQ   = 5'd5;
localparam S_BIAS0_CAP   = 5'd6;
localparam S_BIAS1_REQ   = 5'd7;
localparam S_BIAS1_CAP   = 5'd8;
localparam S_W_REQ       = 5'd9;
localparam S_W_CAP       = 5'd10;
localparam S_CONV1_INIT  = 5'd11;
localparam S_CONV2_INIT  = 5'd12;
localparam S_READ_REQ    = 5'd13;
localparam S_CALC        = 5'd15;
localparam S_WRITE       = 5'd16;
localparam S_FIN_REQ     = 5'd17;
localparam S_FIN_WRITE   = 5'd18;
localparam S_DONE        = 5'd19;
localparam S_MAC         = 5'd20;
localparam S_QUANT       = 5'd21;
localparam S_ADDR_CALC   = 5'd22;
localparam S_ROW_CAP     = 5'd23;
localparam S_ROW_XCAP    = 5'd24;
localparam S_ROW_FLUSH   = 5'd25;
localparam S_MAC_ACC     = 5'd26;

reg [4:0] state;
reg [9:0] wait_count;
reg layer;
reg [2:0] weight_addr;
reg [3:0] tap_idx;
reg [3:0] tap_idx_q;
reg [1:0] byte_sel_q;

reg [5:0] feature_size;
reg [5:0] in_size;
reg [5:0] out_size;
reg [15:0] total_elems;
reg [15:0] elem_idx;
reg [5:0] row;
reg [5:0] col;
reg [15:0] row_base;
reg [9:0] output_base;
reg [31:0] pack_word;
reg signed [31:0] acc;
reg signed [7:0] result_q;
reg signed [7:0] bias0;
reg signed [7:0] bias1;

reg signed [7:0] w0 [0:8];
reg signed [7:0] w1 [0:8];

reg [15:0] tap_offset_c;
reg signed [7:0] row_w0_c;
reg signed [7:0] row_w1_c;
reg signed [7:0] row_w2_c;
reg [9:0] read_addr_q;
reg [1:0] read_byte_sel_q;
reg [1:0] row_scan;
reg       cross_word_q;
reg [31:0] row_word0_q;
reg signed [31:0] prod0_q;
reg signed [31:0] prod1_q;
reg signed [31:0] prod2_q;
reg prod_valid_q;
reg signed [31:0] mac_prod_q;

wire signed [31:0] bias0_q12 = {{24{bias0[7]}}, bias0} <<< 6;
wire signed [31:0] bias1_q12 = {{24{bias1[7]}}, bias1} <<< 6;

wire signed [7:0] read_pixel = get_byte(doutb, byte_sel_q);
wire signed [7:0] read_weight = layer ? w1[tap_idx_q] : w0[tap_idx_q];
wire signed [31:0] mac_next = acc + mul_q(read_pixel, read_weight);
wire [31:0] pack_next = put_byte(pack_word, elem_idx[1:0], result_q);
wire last_elem = (elem_idx == (total_elems - 16'd1));
wire word_done = (elem_idx[1:0] == 2'd3) || last_elem;
wire [15:0] elem_index_next = row_base + {10'd0, col} + tap_offset_c;
wire [3:0] next_tap_index = tap_idx + 4'd1;
wire [15:0] elem_index_after_next = row_base + {10'd0, col} + tap_offset_for(next_tap_index);
wire [9:0] source_base = layer ? INTER_BASE : INPUT_BASE;
wire [15:0] first_row_word_index = row_base + {10'd0, col};
wire [15:0] row_word_index = row_base + {10'd0, col} + row_offset_for(row_scan);
wire [15:0] next_row_word_index = row_base + {10'd0, col} + row_offset_for(row_scan + 2'd1);
wire row_last_col = (col == (out_size - 6'd1));
wire [5:0] next_pixel_col = row_last_col ? 6'd0 : (col + 6'd1);
wire [15:0] next_pixel_row_base = row_last_col ? (row_base + {10'd0, in_size}) : row_base;
wire [15:0] next_pixel_first_index = next_pixel_row_base + {10'd0, next_pixel_col};
wire [7:0] row_advance_sum = {6'd0, read_byte_sel_q} + {2'd0, in_size};
wire [9:0] row_advance_addr = read_addr_q + {5'd0, row_advance_sum[7:2]};
wire [1:0] row_advance_sel = row_advance_sum[1:0];
wire [31:0] dot_word0_c = (state == S_ROW_XCAP) ? row_word0_q : doutb;
wire [31:0] dot_word1_c = (state == S_ROW_XCAP) ? doutb : 32'd0;
wire signed [7:0] dot_pix0_c = get_window_byte(dot_word0_c, dot_word1_c, read_byte_sel_q, 2'd0);
wire signed [7:0] dot_pix1_c = get_window_byte(dot_word0_c, dot_word1_c, read_byte_sel_q, 2'd1);
wire signed [7:0] dot_pix2_c = get_window_byte(dot_word0_c, dot_word1_c, read_byte_sel_q, 2'd2);
wire signed [31:0] prod0_c = mul_q(dot_pix0_c, row_w0_c);
wire signed [31:0] prod1_c = mul_q(dot_pix1_c, row_w1_c);
wire signed [31:0] prod2_c = mul_q(dot_pix2_c, row_w2_c);
wire signed [31:0] prod_sum_q = prod0_q + prod1_q + prod2_q;

integer i;

function signed [31:0] mul_q;
    input signed [7:0] a;
    input signed [7:0] b;
    begin
        mul_q = $signed({{24{a[7]}}, a}) * $signed({{24{b[7]}}, b});
    end
endfunction

function [15:0] row_offset_for;
    input [1:0] idx;
    begin
        case (idx)
            2'd0: row_offset_for = 16'd0;
            2'd1: row_offset_for = {10'd0, in_size};
            default: row_offset_for = {9'd0, in_size, 1'b0};
        endcase
    end
endfunction

function signed [31:0] dot3_word;
    input [31:0] word0;
    input [31:0] word1;
    input [1:0] start_sel;
    input signed [7:0] weight0;
    input signed [7:0] weight1;
    input signed [7:0] weight2;
    reg signed [7:0] p0;
    reg signed [7:0] p1;
    reg signed [7:0] p2;
    begin
        p0 = get_byte(word0, start_sel);
        p1 = (start_sel == 2'd3) ? get_byte(word1, 2'd0) :
             get_byte(word0, start_sel + 2'd1);
        p2 = (start_sel[1] == 1'b0) ? get_byte(word0, start_sel + 2'd2) :
             get_byte(word1, {1'b0, start_sel[0]});

        dot3_word = mul_q(p0, weight0) + mul_q(p1, weight1) + mul_q(p2, weight2);
    end
endfunction

function signed [7:0] get_byte;
    input [31:0] word;
    input [1:0] sel;
    begin
        case (sel)
            2'd0: get_byte = word[31:24];
            2'd1: get_byte = word[23:16];
            2'd2: get_byte = word[15:8];
            default: get_byte = word[7:0];
        endcase
    end
endfunction

function signed [7:0] get_window_byte;
    input [31:0] word0;
    input [31:0] word1;
    input [1:0] start_sel;
    input [1:0] tap_col;
    begin
        case (tap_col)
            2'd0: get_window_byte = get_byte(word0, start_sel);
            2'd1: get_window_byte = (start_sel == 2'd3) ?
                                     get_byte(word1, 2'd0) :
                                     get_byte(word0, start_sel + 2'd1);
            default: get_window_byte = (start_sel[1] == 1'b0) ?
                                       get_byte(word0, start_sel + 2'd2) :
                                       get_byte(word1, {1'b0, start_sel[0]});
        endcase
    end
endfunction

function [31:0] put_byte;
    input [31:0] word;
    input [1:0] sel;
    input [7:0] value;
    begin
        case (sel)
            2'd0: put_byte = {value, word[23:0]};
            2'd1: put_byte = {word[31:24], value, word[15:0]};
            2'd2: put_byte = {word[31:16], value, word[7:0]};
            default: put_byte = {word[31:8], value};
        endcase
    end
endfunction

function signed [7:0] quantize_q12;
    input signed [31:0] value;
    reg sign_bit;
    reg [31:0] magnitude;
    reg [31:0] base;
    reg [5:0] fraction;
    reg [31:0] rounded_mag;
    reg signed [32:0] rounded_signed;
    begin
        sign_bit = value[31];
        magnitude = sign_bit ? (~value + 32'd1) : value;
        base = magnitude >> 6;
        fraction = magnitude[5:0];
        rounded_mag = base + ((fraction > 6'd32) ||
                              ((fraction == 6'd32) && (base[0] == 1'b1)));
        rounded_signed = sign_bit ? -$signed({1'b0, rounded_mag}) :
                                    $signed({1'b0, rounded_mag});

        if (rounded_signed > 33'sd127) begin
            quantize_q12 = 8'sh7f;
        end
        else if (rounded_signed < -33'sd128) begin
            quantize_q12 = -8'sd128;
        end
        else begin
            quantize_q12 = rounded_signed[7:0];
        end
    end
endfunction

function [15:0] square_elems;
    input [5:0] side;
    begin
        case (side)
            6'd6:  square_elems = 16'd36;
            6'd8:  square_elems = 16'd64;
            6'd10: square_elems = 16'd100;
            6'd12: square_elems = 16'd144;
            6'd14: square_elems = 16'd196;
            6'd16: square_elems = 16'd256;
            6'd18: square_elems = 16'd324;
            6'd20: square_elems = 16'd400;
            6'd22: square_elems = 16'd484;
            6'd24: square_elems = 16'd576;
            6'd26: square_elems = 16'd676;
            6'd28: square_elems = 16'd784;
            6'd30: square_elems = 16'd900;
            default: square_elems = 16'd0;
        endcase
    end
endfunction

function [15:0] tap_offset_for;
    input [3:0] idx;
    begin
        case (idx)
            4'd0: tap_offset_for = 16'd0;
            4'd1: tap_offset_for = 16'd1;
            4'd2: tap_offset_for = 16'd2;
            4'd3: tap_offset_for = {10'd0, in_size};
            4'd4: tap_offset_for = {10'd0, in_size} + 16'd1;
            4'd5: tap_offset_for = {10'd0, in_size} + 16'd2;
            4'd6: tap_offset_for = {9'd0, in_size, 1'b0};
            4'd7: tap_offset_for = {9'd0, in_size, 1'b0} + 16'd1;
            default: tap_offset_for = {9'd0, in_size, 1'b0} + 16'd2;
        endcase
    end
endfunction

always @(*) begin
    tap_offset_c = tap_offset_for(tap_idx);
end

always @(*) begin
    case (row_scan)
        2'd0: begin
            row_w0_c = layer ? w1[0] : w0[0];
            row_w1_c = layer ? w1[1] : w0[1];
            row_w2_c = layer ? w1[2] : w0[2];
        end
        2'd1: begin
            row_w0_c = layer ? w1[3] : w0[3];
            row_w1_c = layer ? w1[4] : w0[4];
            row_w2_c = layer ? w1[5] : w0[5];
        end
        default: begin
            row_w0_c = layer ? w1[6] : w0[6];
            row_w1_c = layer ? w1[7] : w0[7];
            row_w2_c = layer ? w1[8] : w0[8];
        end
    endcase
end

always @(*) begin
    web = 1'b0;
    enb = 1'b0;
    dinb = 32'd0;
    addr = 10'd0;

    case (state)
        S_CFG_REQ: begin
            enb = 1'b1;
            addr = 10'd12;
        end
        S_OUT_REQ: begin
            enb = 1'b1;
            addr = 10'd13;
        end
        S_BIAS0_REQ: begin
            enb = 1'b1;
            addr = 10'd14;
        end
        S_BIAS1_REQ: begin
            enb = 1'b1;
            addr = 10'd15;
        end
        S_W_REQ: begin
            enb = 1'b1;
            addr = {7'd0, weight_addr};
        end
        S_READ_REQ: begin
            enb = 1'b1;
            addr = read_addr_q;
        end
        S_ADDR_CALC: begin
            if (elem_idx != 16'd0) begin
                enb = 1'b1;
                addr = read_addr_q;
            end
        end
        S_ROW_CAP: begin
            if (cross_word_q) begin
                enb = 1'b1;
                addr = read_addr_q + 10'd1;
            end
            else if (row_scan != 2'd2) begin
                enb = 1'b1;
                addr = row_advance_addr;
            end
        end
        S_ROW_XCAP: begin
            if (row_scan != 2'd2) begin
                enb = 1'b1;
                addr = row_advance_addr;
            end
        end
        S_ROW_FLUSH: begin
            enb = 1'b0;
            addr = 10'd0;
        end
        S_MAC: begin
            enb = 1'b0;
            addr = 10'd0;
        end
        S_MAC_ACC: begin
            enb = 1'b0;
            addr = 10'd0;
        end
        S_WRITE: begin
            enb = 1'b1;
            web = 1'b1;
            addr = (layer ? output_base : INTER_BASE) + elem_idx[15:2];
            dinb = pack_word;
        end
        S_FIN_REQ: begin
            enb = 1'b1;
            web = 1'b1;
            addr = 10'd13;
            dinb = {21'd0, output_base, 1'b1};
        end
        default: begin
            web = 1'b0;
            enb = 1'b0;
            dinb = 32'd0;
            addr = 10'd0;
        end
    endcase
end

always @(posedge clk or negedge rstn) begin
    if (!rstn) begin
        state <= S_WAIT;
        wait_count <= 10'd0;
        done <= 1'b0;
        layer <= 1'b0;
        weight_addr <= 3'd0;
        tap_idx <= 4'd0;
        tap_idx_q <= 4'd0;
        byte_sel_q <= 2'd0;
        feature_size <= 6'd0;
        in_size <= 6'd0;
        out_size <= 6'd0;
        total_elems <= 16'd0;
        elem_idx <= 16'd0;
        row <= 6'd0;
        col <= 6'd0;
        row_base <= 16'd0;
        output_base <= DEFAULT_OUT;
        pack_word <= 32'd0;
        acc <= 32'sd0;
        result_q <= 8'sd0;
        read_addr_q <= 10'd0;
        read_byte_sel_q <= 2'd0;
        row_scan <= 2'd0;
        cross_word_q <= 1'b0;
        row_word0_q <= 32'd0;
        prod0_q <= 32'sd0;
        prod1_q <= 32'sd0;
        prod2_q <= 32'sd0;
        prod_valid_q <= 1'b0;
        mac_prod_q <= 32'sd0;
        bias0 <= 8'sd0;
        bias1 <= 8'sd0;
        for (i = 0; i < 9; i = i + 1) begin
            w0[i] <= 8'sd0;
            w1[i] <= 8'sd0;
        end
    end
    else begin
        case (state)
            S_WAIT: begin
                done <= 1'b0;
                if (wait_count == START_WAIT_CYCLES) begin
                    state <= S_CFG_REQ;
                end
                else begin
                    wait_count <= wait_count + 10'd1;
                end
            end

            S_CFG_REQ: begin
                state <= S_CFG_CAP;
            end

            S_CFG_CAP: begin
                feature_size <= doutb[6:1];
                state <= S_OUT_REQ;
            end

            S_OUT_REQ: begin
                state <= S_OUT_CAP;
            end

            S_OUT_CAP: begin
                output_base <= (doutb[10:1] == 10'd0) ? DEFAULT_OUT : doutb[10:1];
                state <= S_BIAS0_REQ;
            end

            S_BIAS0_REQ: begin
                state <= S_BIAS0_CAP;
            end

            S_BIAS0_CAP: begin
                bias0 <= doutb[7:0];
                state <= S_BIAS1_REQ;
            end

            S_BIAS1_REQ: begin
                state <= S_BIAS1_CAP;
            end

            S_BIAS1_CAP: begin
                bias1 <= doutb[7:0];
                weight_addr <= 3'd0;
                state <= S_W_REQ;
            end

            S_W_REQ: begin
                state <= S_W_CAP;
            end

            S_W_CAP: begin
                case (weight_addr)
                    3'd0: begin
                        w0[0] <= doutb[31:24];
                        w0[1] <= doutb[23:16];
                        w0[2] <= doutb[15:8];
                        w0[3] <= doutb[7:0];
                    end
                    3'd1: begin
                        w0[4] <= doutb[31:24];
                        w0[5] <= doutb[23:16];
                        w0[6] <= doutb[15:8];
                        w0[7] <= doutb[7:0];
                    end
                    3'd2: begin
                        w0[8] <= doutb[31:24];
                    end
                    3'd3: begin
                        w1[0] <= doutb[31:24];
                        w1[1] <= doutb[23:16];
                        w1[2] <= doutb[15:8];
                        w1[3] <= doutb[7:0];
                    end
                    3'd4: begin
                        w1[4] <= doutb[31:24];
                        w1[5] <= doutb[23:16];
                        w1[6] <= doutb[15:8];
                        w1[7] <= doutb[7:0];
                    end
                    default: begin
                        w1[8] <= doutb[31:24];
                    end
                endcase

                if (weight_addr == 3'd5) begin
                    state <= S_CONV1_INIT;
                end
                else begin
                    weight_addr <= weight_addr + 3'd1;
                    state <= S_W_REQ;
                end
            end

            S_CONV1_INIT: begin
                layer <= 1'b0;
                in_size <= feature_size;
                out_size <= feature_size - 6'd2;
                total_elems <= square_elems(feature_size - 6'd2);
                elem_idx <= 16'd0;
                row <= 6'd0;
                col <= 6'd0;
                row_base <= 16'd0;
                tap_idx <= 4'd0;
                pack_word <= 32'd0;
                acc <= bias0_q12;
                prod_valid_q <= 1'b0;
                result_q <= 8'sd0;
                state <= S_ADDR_CALC;
            end

            S_CONV2_INIT: begin
                layer <= 1'b1;
                in_size <= feature_size - 6'd2;
                out_size <= feature_size - 6'd4;
                total_elems <= square_elems(feature_size - 6'd4);
                elem_idx <= 16'd0;
                row <= 6'd0;
                col <= 6'd0;
                row_base <= 16'd0;
                tap_idx <= 4'd0;
                pack_word <= 32'd0;
                acc <= bias1_q12;
                prod_valid_q <= 1'b0;
                result_q <= 8'sd0;
                state <= S_ADDR_CALC;
            end

            S_ADDR_CALC: begin
                if (elem_idx == 16'd0) begin
                    prod_valid_q <= 1'b0;
                    read_addr_q <= source_base + elem_index_next[15:2];
                    read_byte_sel_q <= elem_index_next[1:0];
                    state <= S_READ_REQ;
                end
                else begin
                    prod_valid_q <= 1'b0;
                    row_scan <= 2'd0;
                    state <= S_ROW_CAP;
                end
            end

            S_READ_REQ: begin
                tap_idx_q <= tap_idx;
                byte_sel_q <= read_byte_sel_q;
                read_addr_q <= source_base + elem_index_after_next[15:2];
                read_byte_sel_q <= elem_index_after_next[1:0];
                tap_idx <= next_tap_index;
                state <= S_MAC;
            end

            S_MAC: begin
                mac_prod_q <= mul_q(read_pixel, read_weight);
                state <= S_MAC_ACC;
            end

            S_MAC_ACC: begin
                acc <= acc + mac_prod_q;
                if (tap_idx_q == 4'd8) begin
                    state <= S_QUANT;
                end
                else begin
                    state <= S_READ_REQ;
                end
            end

            S_ROW_CAP: begin
                if (cross_word_q) begin
                    if (prod_valid_q) begin
                        acc <= acc + prod_sum_q;
                        prod_valid_q <= 1'b0;
                    end
                    row_word0_q <= doutb;
                    state <= S_ROW_XCAP;
                end
                else begin
                    if (prod_valid_q) begin
                        acc <= acc + prod_sum_q;
                    end
                    prod0_q <= prod0_c;
                    prod1_q <= prod1_c;
                    prod2_q <= prod2_c;
                    prod_valid_q <= 1'b1;
                    if (row_scan == 2'd2) begin
                        state <= S_ROW_FLUSH;
                    end
                    else begin
                        row_scan <= row_scan + 2'd1;
                        read_addr_q <= row_advance_addr;
                        read_byte_sel_q <= row_advance_sel;
                        cross_word_q <= row_advance_sel[1];
                        state <= S_ROW_CAP;
                    end
                end
            end

            S_ROW_XCAP: begin
                if (prod_valid_q) begin
                    acc <= acc + prod_sum_q;
                end
                prod0_q <= prod0_c;
                prod1_q <= prod1_c;
                prod2_q <= prod2_c;
                prod_valid_q <= 1'b1;
                if (row_scan == 2'd2) begin
                    state <= S_ROW_FLUSH;
                end
                else begin
                    row_scan <= row_scan + 2'd1;
                    read_addr_q <= row_advance_addr;
                    read_byte_sel_q <= row_advance_sel;
                    cross_word_q <= row_advance_sel[1];
                    state <= S_ROW_CAP;
                end
            end

            S_ROW_FLUSH: begin
                if (prod_valid_q) begin
                    acc <= acc + prod_sum_q;
                    prod_valid_q <= 1'b0;
                end
                state <= S_QUANT;
            end

            S_QUANT: begin
                result_q <= quantize_q12(acc);
                state <= S_CALC;
            end

            S_CALC: begin
                pack_word <= word_done ? 32'd0 : pack_next;

                if (word_done) begin
                    pack_word <= pack_next;
                    state <= S_WRITE;
                end
                else begin
                    read_addr_q <= source_base + next_pixel_first_index[15:2];
                    read_byte_sel_q <= next_pixel_first_index[1:0];
                    cross_word_q <= next_pixel_first_index[1];
                    elem_idx <= elem_idx + 16'd1;
                    tap_idx <= 4'd0;
                    acc <= layer ? bias1_q12 : bias0_q12;
                    if (col == out_size - 6'd1) begin
                        col <= 6'd0;
                        row <= row + 6'd1;
                        row_base <= row_base + {10'd0, in_size};
                    end
                    else begin
                        col <= col + 6'd1;
                    end
                    state <= S_ADDR_CALC;
                end
            end

            S_WRITE: begin
                if (last_elem) begin
                    state <= layer ? S_FIN_REQ : S_CONV2_INIT;
                end
                else begin
                    read_addr_q <= source_base + next_pixel_first_index[15:2];
                    read_byte_sel_q <= next_pixel_first_index[1:0];
                    cross_word_q <= next_pixel_first_index[1];
                    elem_idx <= elem_idx + 16'd1;
                    tap_idx <= 4'd0;
                    acc <= layer ? bias1_q12 : bias0_q12;
                    if (col == out_size - 6'd1) begin
                        col <= 6'd0;
                        row <= row + 6'd1;
                        row_base <= row_base + {10'd0, in_size};
                    end
                    else begin
                        col <= col + 6'd1;
                    end
                    state <= S_ADDR_CALC;
                end
            end

            S_FIN_REQ: begin
                state <= S_FIN_WRITE;
            end

            S_FIN_WRITE: begin
                done <= 1'b1;
                state <= S_DONE;
            end

            S_DONE: begin
                done <= 1'b1;
            end

            default: begin
                state <= S_WAIT;
            end
        endcase
    end
end

endmodule
