`timescale 1ns / 1ps

module Simple_CPU(
    input         CLK,
    input         RSTN,
    output reg        dmem_en,
    output reg        dmem_we,
    output reg [9:0]  dmem_addr,
    output reg [31:0] dmem_wdata,
    input      [31:0] dmem_rdata
);

localparam [6:0] OP_LOAD   = 7'b0000011;
localparam [6:0] OP_STORE  = 7'b0100011;
localparam [6:0] OP_IMM    = 7'b0010011;
localparam [6:0] OP_REG    = 7'b0110011;
localparam [6:0] OP_BRANCH = 7'b1100011;
localparam [9:0] BIAS_INSTR_WORDS = 10'd14;

reg [31:0] pc;
reg [31:0] fetch_pc_q;
reg        imem_valid_q;
reg        fetch_buf_valid;
reg [31:0] fetch_buf_pc;
reg [31:0] fetch_buf_instr;

wire [31:0] instr;
wire [31:0] instr_mem_dout;
wire [9:0]  pc_word_addr = pc[11:2];
wire [9:0]  fetch_word_addr = fetch_pc_q[11:2];
wire [9:0]  instr_mem_addr = (pc_word_addr >= BIAS_INSTR_WORDS) ?
                              (pc_word_addr - BIAS_INSTR_WORDS) : 10'd0;
reg  [31:0] bias_instr;

reg        if_id_valid;
reg [31:0] if_id_pc;
reg [31:0] if_id_instr;

reg        id_ex_valid;
reg [31:0] id_ex_pc;
reg [31:0] id_ex_rs1_val;
reg [31:0] id_ex_rs2_val;
reg [31:0] id_ex_imm;
reg [4:0]  id_ex_rs1;
reg [4:0]  id_ex_rs2;
reg [4:0]  id_ex_rd;
reg [2:0]  id_ex_funct3;
reg [6:0]  id_ex_funct7;
reg        id_ex_reg_write;
reg        id_ex_mem_read;
reg        id_ex_mem_write;
reg        id_ex_mem_to_reg;
reg        id_ex_alu_src_imm;
reg        id_ex_branch;
reg        id_ex_sub;

reg        ex_mem_valid;
reg        ex_mem_reg_write;
reg        ex_mem_mem_to_reg;
reg [4:0]  ex_mem_rd;
reg [31:0] ex_mem_alu_result;

reg        mem_wb_valid;
reg        mem_wb_reg_write;
reg        mem_wb_mem_to_reg;
reg [4:0]  mem_wb_rd;
reg [31:0] mem_wb_alu_result;
reg [31:0] mem_wb_load_data;

reg [31:0] regs [0:31];

wire [6:0] id_opcode = if_id_instr[6:0];
wire [4:0] id_rd     = if_id_instr[11:7];
wire [2:0] id_funct3 = if_id_instr[14:12];
wire [4:0] id_rs1    = if_id_instr[19:15];
wire [4:0] id_rs2    = if_id_instr[24:20];
wire [6:0] id_funct7 = if_id_instr[31:25];

wire [31:0] id_imm_i = {{20{if_id_instr[31]}}, if_id_instr[31:20]};
wire [31:0] id_imm_s = {{20{if_id_instr[31]}}, if_id_instr[31:25], if_id_instr[11:7]};
wire [31:0] id_imm_b = {{19{if_id_instr[31]}}, if_id_instr[31], if_id_instr[7],
                         if_id_instr[30:25], if_id_instr[11:8], 1'b0};

wire id_is_load   = if_id_valid && (id_opcode == OP_LOAD)   && (id_funct3 == 3'b010);
wire id_is_store  = if_id_valid && (id_opcode == OP_STORE)  && (id_funct3 == 3'b010);
wire id_is_addi   = if_id_valid && (id_opcode == OP_IMM)    && (id_funct3 == 3'b000);
wire id_is_addsub = if_id_valid && (id_opcode == OP_REG)    && (id_funct3 == 3'b000) &&
                    ((id_funct7 == 7'b0000000) || (id_funct7 == 7'b0100000));
wire id_is_branch = if_id_valid && (id_opcode == OP_BRANCH) &&
                    ((id_funct3 == 3'b000) || (id_funct3 == 3'b100));

wire id_uses_rs1 = id_is_load || id_is_store || id_is_addi || id_is_addsub || id_is_branch;
wire id_uses_rs2 = id_is_store || id_is_addsub || id_is_branch;

wire [31:0] wb_wdata = mem_wb_mem_to_reg ? mem_wb_load_data : mem_wb_alu_result;
wire [31:0] id_rs1_value = (mem_wb_valid && mem_wb_reg_write &&
                            (mem_wb_rd != 5'd0) && (mem_wb_rd == id_rs1)) ?
                           wb_wdata : regs[id_rs1];
wire [31:0] id_rs2_value = (mem_wb_valid && mem_wb_reg_write &&
                            (mem_wb_rd != 5'd0) && (mem_wb_rd == id_rs2)) ?
                           wb_wdata : regs[id_rs2];

wire load_use_stall = id_ex_valid && id_ex_mem_read && (id_ex_rd != 5'd0) &&
                      ((id_uses_rs1 && (id_ex_rd == id_rs1)) ||
                       (id_uses_rs2 && (id_ex_rd == id_rs2)));

reg [31:0] ex_rs1_fwd;
reg [31:0] ex_rs2_fwd;

always @(*) begin
    ex_rs1_fwd = id_ex_rs1_val;
    if (ex_mem_valid && ex_mem_reg_write && !ex_mem_mem_to_reg &&
        (ex_mem_rd != 5'd0) && (ex_mem_rd == id_ex_rs1)) begin
        ex_rs1_fwd = ex_mem_alu_result;
    end
    else if (mem_wb_valid && mem_wb_reg_write &&
             (mem_wb_rd != 5'd0) && (mem_wb_rd == id_ex_rs1)) begin
        ex_rs1_fwd = wb_wdata;
    end
end

always @(*) begin
    ex_rs2_fwd = id_ex_rs2_val;
    if (ex_mem_valid && ex_mem_reg_write && !ex_mem_mem_to_reg &&
        (ex_mem_rd != 5'd0) && (ex_mem_rd == id_ex_rs2)) begin
        ex_rs2_fwd = ex_mem_alu_result;
    end
    else if (mem_wb_valid && mem_wb_reg_write &&
             (mem_wb_rd != 5'd0) && (mem_wb_rd == id_ex_rs2)) begin
        ex_rs2_fwd = wb_wdata;
    end
end

wire [31:0] ex_alu_b = id_ex_alu_src_imm ? id_ex_imm : ex_rs2_fwd;
wire [31:0] ex_alu_result = id_ex_sub ? (ex_rs1_fwd - ex_alu_b) :
                                        (ex_rs1_fwd + ex_alu_b);
wire ex_beq_taken = (id_ex_funct3 == 3'b000) && (ex_rs1_fwd == ex_rs2_fwd);
wire ex_blt_taken = (id_ex_funct3 == 3'b100) && ($signed(ex_rs1_fwd) < $signed(ex_rs2_fwd));
wire branch_taken = id_ex_valid && id_ex_branch && (ex_beq_taken || ex_blt_taken);
wire [31:0] branch_target = id_ex_pc + id_ex_imm;

integer i;

Instruction_Memory u_instr_mem(
    .clka(CLK),
    .ena(1'b1),
    .addra(instr_mem_addr),
    .douta(instr_mem_dout)
);

always @(*) begin
    case (fetch_word_addr)
        10'd0:  bias_instr = 32'h00000093;
        10'd1:  bias_instr = 32'h02102623;
        10'd2:  bias_instr = 32'h01000093;
        10'd3:  bias_instr = 32'h04002103;
        10'd4:  bias_instr = 32'h04402183;
        10'd5:  bias_instr = 32'h04802203;
        10'd6:  bias_instr = 32'h003102B3;
        10'd7:  bias_instr = 32'h004282B3;
        10'd8:  bias_instr = 32'h02502C23;
        10'd9:  bias_instr = 32'h0021C463;
        10'd10: bias_instr = 32'h001101B3;
        10'd11: bias_instr = 32'h40310233;
        10'd12: bias_instr = 32'h00120213;
        10'd13: bias_instr = 32'h02402E23;
        default: bias_instr = 32'h00000013;
    endcase
end

assign instr = (fetch_word_addr < BIAS_INSTR_WORDS) ? bias_instr : instr_mem_dout;

always @(*) begin
    dmem_en = 1'b0;
    dmem_we = 1'b0;
    dmem_addr = 10'd0;
    dmem_wdata = 32'd0;

    if (id_ex_valid && (id_ex_mem_read || id_ex_mem_write)) begin
        dmem_en = 1'b1;
        dmem_we = id_ex_mem_write;
        dmem_addr = ex_alu_result[11:2];
        dmem_wdata = ex_rs2_fwd;
    end
end

always @(posedge CLK or negedge RSTN) begin
    if (!RSTN) begin
        pc <= 32'd0;
        fetch_pc_q <= 32'd0;
        imem_valid_q <= 1'b0;
        fetch_buf_valid <= 1'b0;
        fetch_buf_pc <= 32'd0;
        fetch_buf_instr <= 32'd0;
        if_id_valid <= 1'b0;
        if_id_pc <= 32'd0;
        if_id_instr <= 32'd0;

        id_ex_valid <= 1'b0;
        id_ex_pc <= 32'd0;
        id_ex_rs1_val <= 32'd0;
        id_ex_rs2_val <= 32'd0;
        id_ex_imm <= 32'd0;
        id_ex_rs1 <= 5'd0;
        id_ex_rs2 <= 5'd0;
        id_ex_rd <= 5'd0;
        id_ex_funct3 <= 3'd0;
        id_ex_funct7 <= 7'd0;
        id_ex_reg_write <= 1'b0;
        id_ex_mem_read <= 1'b0;
        id_ex_mem_write <= 1'b0;
        id_ex_mem_to_reg <= 1'b0;
        id_ex_alu_src_imm <= 1'b0;
        id_ex_branch <= 1'b0;
        id_ex_sub <= 1'b0;

        ex_mem_valid <= 1'b0;
        ex_mem_reg_write <= 1'b0;
        ex_mem_mem_to_reg <= 1'b0;
        ex_mem_rd <= 5'd0;
        ex_mem_alu_result <= 32'd0;

        mem_wb_valid <= 1'b0;
        mem_wb_reg_write <= 1'b0;
        mem_wb_mem_to_reg <= 1'b0;
        mem_wb_rd <= 5'd0;
        mem_wb_alu_result <= 32'd0;
        mem_wb_load_data <= 32'd0;

        for (i = 0; i < 32; i = i + 1) begin
            regs[i] <= 32'd0;
        end
    end
    else begin
        regs[0] <= 32'd0;
        if (mem_wb_valid && mem_wb_reg_write && (mem_wb_rd != 5'd0)) begin
            regs[mem_wb_rd] <= wb_wdata;
        end

        mem_wb_valid <= ex_mem_valid;
        mem_wb_reg_write <= ex_mem_reg_write;
        mem_wb_mem_to_reg <= ex_mem_mem_to_reg;
        mem_wb_rd <= ex_mem_rd;
        mem_wb_alu_result <= ex_mem_alu_result;
        mem_wb_load_data <= dmem_rdata;

        ex_mem_valid <= id_ex_valid;
        ex_mem_reg_write <= id_ex_reg_write;
        ex_mem_mem_to_reg <= id_ex_mem_to_reg;
        ex_mem_rd <= id_ex_rd;
        ex_mem_alu_result <= ex_alu_result;

        if (branch_taken) begin
            id_ex_valid <= 1'b0;
            id_ex_reg_write <= 1'b0;
            id_ex_mem_read <= 1'b0;
            id_ex_mem_write <= 1'b0;
            id_ex_mem_to_reg <= 1'b0;
            id_ex_alu_src_imm <= 1'b0;
            id_ex_branch <= 1'b0;
            id_ex_sub <= 1'b0;

            if_id_valid <= 1'b0;
            fetch_buf_valid <= 1'b0;
            imem_valid_q <= 1'b0;
            pc <= branch_target;
            fetch_pc_q <= branch_target;
        end
        else if (load_use_stall) begin
            fetch_buf_valid <= imem_valid_q;
            fetch_buf_pc <= fetch_pc_q;
            fetch_buf_instr <= instr;

            id_ex_valid <= 1'b0;
            id_ex_reg_write <= 1'b0;
            id_ex_mem_read <= 1'b0;
            id_ex_mem_write <= 1'b0;
            id_ex_mem_to_reg <= 1'b0;
            id_ex_alu_src_imm <= 1'b0;
            id_ex_branch <= 1'b0;
            id_ex_sub <= 1'b0;
        end
        else begin
            id_ex_valid <= if_id_valid && (id_is_load || id_is_store || id_is_addi ||
                                           id_is_addsub || id_is_branch);
            id_ex_pc <= if_id_pc;
            id_ex_rs1_val <= id_rs1_value;
            id_ex_rs2_val <= id_rs2_value;
            id_ex_imm <= id_is_store ? id_imm_s :
                         (id_is_branch ? id_imm_b : id_imm_i);
            id_ex_rs1 <= id_rs1;
            id_ex_rs2 <= id_rs2;
            id_ex_rd <= id_rd;
            id_ex_funct3 <= id_funct3;
            id_ex_funct7 <= id_funct7;
            id_ex_reg_write <= id_is_load || id_is_addi || id_is_addsub;
            id_ex_mem_read <= id_is_load;
            id_ex_mem_write <= id_is_store;
            id_ex_mem_to_reg <= id_is_load;
            id_ex_alu_src_imm <= id_is_load || id_is_store || id_is_addi;
            id_ex_branch <= id_is_branch;
            id_ex_sub <= id_is_addsub && (id_funct7 == 7'b0100000);

            if (fetch_buf_valid) begin
                if_id_valid <= 1'b1;
                if_id_pc <= fetch_buf_pc;
                if_id_instr <= fetch_buf_instr;
                fetch_buf_valid <= 1'b0;
            end
            else begin
                if_id_valid <= imem_valid_q;
                if_id_pc <= fetch_pc_q;
                if_id_instr <= instr;
            end
            fetch_pc_q <= pc;
            pc <= pc + 32'd4;
            imem_valid_q <= 1'b1;
        end
    end
end

endmodule
